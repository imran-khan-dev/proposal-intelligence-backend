"""Checkpoint integration tests for the real baseline runner.

All tests use deterministic mock providers and in-memory pages.  No real LLM
provider is contacted and no network or credentials are required.

Covers the ten required behaviors:
  1. Successful section checkpoint persistence.
  2. Resume skips previously successful sections.
  3. Failed section remains retryable.
  4. Retry does not overwrite original failure history.
  5. Interrupted execution retains completed section results.
  6. Resumed execution avoids duplicate provider calls.
  7. Different PDFs cannot share checkpoints.
  8. Changed source hash invalidates incompatible checkpoints.
  9. Changed model/provider configuration invalidates incompatible checkpoints.
  10. Duplicate section identifiers are rejected or handled safely.
"""

from __future__ import annotations

from app.modules.rfp.section_extraction import (
    Actionability,
    ExtractionCategory,
    ExtractedItem,
    Section,
    SectionExtraction,
    SectionExtractionOutcome,
    identify_sections,
)
from app.requirements.classification import RequirementCategory, RequirementModality

from tests.eval_dataset.rfp_benchmark_v1.harness_validation.checkpointing import (
    build_config,
    config_compatible,
    load_section_checkpoint,
    load_section_checkpoints,
    save_section_checkpoint,
    section_key_for,
)
from tests.eval_dataset.rfp_benchmark_v1.harness_validation.mock_provider import MockProvider
from tests.eval_dataset.run_baseline import process_pages
from tests.fixtures import rfp_fixtures as fx

DOC_ID = "docA"
SOURCE_HASH = "d4f3aeb606aee36c755951498ac692a68fe1f6e43657f52dec9fce44e9296f06"
PROVIDER_NAME = "MockProvider"
MODEL_NAME = "mock-model"
MAX_CHARS = 7000


def _item(text: str) -> ExtractedItem:
    return ExtractedItem(
        text=text,
        item_type=ExtractionCategory.REQUIREMENT,
        actionability=Actionability.ACTIONABLE,
        category=RequirementCategory.FUNCTIONAL,
        modality=RequirementModality.MANDATORY,
        confidence=0.9,
    )


def _ok_response() -> SectionExtraction:
    return SectionExtraction(items=[_item("The contractor shall provide a portal.")])


def _sections(pages):
    return identify_sections(pages, document_id=DOC_ID, max_chars=MAX_CHARS)


def _config(source_hash=SOURCE_HASH, provider=PROVIDER_NAME, model=MODEL_NAME):
    return build_config(source_hash, provider, model, MAX_CHARS, "rfp_benchmark_v1")


def _run_once(pages, provider, output_dir, source_hash=SOURCE_HASH, retry_failed=False):
    return process_pages(
        pages, DOC_ID, source_hash, provider, PROVIDER_NAME, MODEL_NAME,
        output_dir, max_chars=MAX_CHARS, retry_failed=retry_failed,
    )


# ---------------------------------------------------------------------------
# 1. Successful section checkpoint persistence.
# ---------------------------------------------------------------------------


def test_successful_section_checkpoint_persistence(tmp_path):
    pages = fx.make_pages([
        "1. Scope of Work\nThe contractor shall provide a portal.\n",
    ])
    output_dir = str(tmp_path / "checkpoints")
    provider = MockProvider(responses=[_ok_response()])
    result, keyed, _ = _run_once(pages, provider, output_dir)

    assert result.completed_sections >= 1
    for key, section in keyed:
        rec = load_section_checkpoint(output_dir, DOC_ID, key)
        assert rec is not None, f"no checkpoint for {key}"
        assert rec["status"] == "completed"
        assert rec["document_id"] == DOC_ID
        assert rec["section_title"] == section.title
        assert rec["section_path"] == section.path
        assert len(rec["items"]) >= 1
        assert rec["config"]["source_hash"] == SOURCE_HASH
        assert rec["config"]["provider"] == PROVIDER_NAME
        assert rec["config"]["model"] == MODEL_NAME
        assert len(rec["attempts"]) >= 1
        assert rec["attempts"][0]["attempt"] == "original"


# ---------------------------------------------------------------------------
# 2. Resume skips previously successful sections.
# ---------------------------------------------------------------------------


def test_resume_skips_previously_successful_sections(tmp_path):
    pages = fx.make_pages([
        "1. Scope of Work\nThe contractor shall provide a portal.\n2. Functional Requirements\nThe system must support SSO.\n",
    ])
    output_dir = str(tmp_path / "checkpoints")
    provider = MockProvider(responses=[_ok_response(), _ok_response()])

    _, keyed, _ = _run_once(pages, provider, output_dir)
    calls_after_first = provider.call_count

    # Re-run against the same checkpoint directory: completed sections resume.
    _, keyed2, _ = _run_once(pages, provider, output_dir)

    assert provider.call_count == calls_after_first, "provider was re-called on resume"
    assert len(keyed2) == len(keyed)
    for key, section in keyed2:
        rec = load_section_checkpoint(output_dir, DOC_ID, key)
        assert rec is not None and rec["status"] == "completed"


# ---------------------------------------------------------------------------
# 3. Failed section remains retryable.
# ---------------------------------------------------------------------------


def test_failed_section_remains_retryable(tmp_path):
    pages = fx.make_pages([
        "1. Scope of Work\nThe contractor shall provide a portal.\n2. Functional Requirements\nThe system must support SSO.\n",
    ])
    sections = _sections(pages)
    failing_title = sections[1].title  # second section
    output_dir = str(tmp_path / "checkpoints")
    provider = MockProvider(fail_sections=[failing_title])

    _, keyed, _ = _run_once(pages, provider, output_dir)

    failed_key = None
    for key, section in keyed:
        rec = load_section_checkpoint(output_dir, DOC_ID, key)
        if section.title == failing_title:
            failed_key = key
            assert rec is not None
            assert rec["status"] == "failed"
            assert rec["error"] is not None

    assert failed_key is not None, "failing section was not recorded"
    # The failed section is not marked completed, so it remains retryable.
    assert not load_section_checkpoint(output_dir, DOC_ID, failed_key)["status"] == "completed"


# ---------------------------------------------------------------------------
# 4. Retry does not overwrite original failure history.
# ---------------------------------------------------------------------------


def test_retry_does_not_overwrite_original_failure_history(tmp_path):
    pages = fx.make_pages([
        "1. Scope of Work\nThe contractor shall provide a portal.\n",
    ])
    sections = _sections(pages)
    failing_title = sections[0].title
    output_dir = str(tmp_path / "checkpoints")

    # First attempt fails.
    provider_fail = MockProvider(fail_sections=[failing_title])
    _, keyed, _ = _run_once(pages, provider_fail, output_dir)
    key = keyed[0][0]
    rec_before = load_section_checkpoint(output_dir, DOC_ID, key)
    assert rec_before["status"] == "failed"
    assert rec_before["attempts"][0]["attempt"] == "original"
    assert rec_before["attempts"][0]["status"] == "failed"
    original_attempt = dict(rec_before["attempts"][0])

    # Retry succeeds.
    provider_ok = MockProvider(responses=[_ok_response()])
    from tests.eval_dataset.rfp_benchmark_v1.harness_validation.checkpointing import retry_failed_sections
    retry_failed_sections(
        pages, DOC_ID, provider_ok, output_dir, _config(), keyed, max_chars=MAX_CHARS,
    )

    rec_after = load_section_checkpoint(output_dir, DOC_ID, key)
    attempts = rec_after["attempts"]
    assert len(attempts) == 2
    assert attempts[0] == original_attempt, "original failure history was overwritten"
    assert attempts[0]["attempt"] == "original"
    assert attempts[0]["status"] == "failed"
    assert attempts[1]["attempt"] == "retry"


# ---------------------------------------------------------------------------
# 5. Interrupted execution retains completed section results.
# ---------------------------------------------------------------------------


def test_interrupted_execution_retains_completed_section_results(tmp_path):
    pages = fx.make_pages([
        "1. Scope of Work\nThe contractor shall provide a portal.\n2. Functional Requirements\nThe system must support SSO.\n",
    ])
    sections = _sections(pages)
    failing_title = sections[1].title
    output_dir = str(tmp_path / "checkpoints")
    provider = MockProvider(fail_sections=[failing_title], responses=[_ok_response()])

    _, keyed, _ = _run_once(pages, provider, output_dir)

    recs = load_section_checkpoints(output_dir, DOC_ID)
    completed = [k for k, r in recs.items() if r["status"] == "completed"]
    failed = [k for k, r in recs.items() if r["status"] == "failed"]

    assert len(completed) >= 1, "no completed sections were checkpointed"
    assert len(failed) >= 1, "the failing section was not recorded as failed"
    # Completed section results are retained even though execution did not
    # finish cleanly (a later section failed / interrupted the run).
    for key in completed:
        rec = recs[key]
        assert rec["status"] == "completed"
        assert len(rec["items"]) >= 1
        assert rec["error"] is None


# ---------------------------------------------------------------------------
# 6. Resumed execution avoids duplicate provider calls.
# ---------------------------------------------------------------------------


def test_resumed_execution_avoids_duplicate_provider_calls(tmp_path):
    pages = fx.make_pages([
        "1. Scope of Work\nThe contractor shall provide a portal.\n2. Functional Requirements\nThe system must support SSO.\n",
    ])
    sections = _sections(pages)
    output_dir = str(tmp_path / "checkpoints")
    provider = MockProvider(responses=[_ok_response(), _ok_response()])

    # Full run: one provider call per section.
    _, keyed, _ = _run_once(pages, provider, output_dir)
    calls_after_full_run = provider.call_count
    assert calls_after_full_run == len(sections), provider.call_count

    # Resume: no additional calls for already-completed sections.
    _, keyed2, _ = _run_once(pages, provider, output_dir)
    assert provider.call_count == calls_after_full_run, "duplicate provider calls on resume"

    total_sections = len(keyed2)
    assert provider.call_count == total_sections


# ---------------------------------------------------------------------------
# 7. Different PDFs cannot share checkpoints.
# ---------------------------------------------------------------------------


def test_different_pdfs_cannot_share_checkpoints(tmp_path):
    pages = fx.make_pages([
        "1. Scope of Work\nThe contractor shall provide a portal.\n",
    ])
    output_dir = str(tmp_path / "checkpoints")
    provider = MockProvider(responses=[_ok_response()])

    _, keyed, _ = _run_once(pages, provider, output_dir, source_hash=SOURCE_HASH)

    recs_a = load_section_checkpoints(output_dir, DOC_ID)
    assert len(recs_a) >= 1
    assert all(r["document_id"] == DOC_ID for r in recs_a.values())

    # A different document id sees no checkpoints for this output directory.
    recs_b = load_section_checkpoints(output_dir, "docB")
    assert recs_b == {}

    # Even the same section key under a different document is isolated.
    for key in recs_a:
        assert load_section_checkpoint(output_dir, "docB", key) is None


# ---------------------------------------------------------------------------
# 8. Changed source hash invalidates incompatible checkpoints.
# ---------------------------------------------------------------------------


def test_changed_source_hash_invalidates_checkpoint(tmp_path):
    output_dir = str(tmp_path / "checkpoints")
    pages = fx.make_pages(["1. Scope of Work\nThe contractor shall provide a portal.\n"])
    sections = _sections(pages)
    section = sections[0]
    outcome = SectionExtractionOutcome(
        section_title=section.title, section_path=section.path, pages=[1],
        status="completed", items=[_item("x")],
    )
    key = section_key_for(section)

    save_section_checkpoint(
        output_dir, DOC_ID, key, section, outcome,
        attempt={"status": "completed", "error": None, "timestamp": "t", "attempt": "original"},
        config=_config(source_hash="hash-alpha"),
    )
    rec = load_section_checkpoint(output_dir, DOC_ID, key)
    assert config_compatible(rec, _config(source_hash="hash-alpha")) is True
    assert config_compatible(rec, _config(source_hash="hash-beta")) is False

    # A resume with a different hash must not treat this section as completed.
    assert not (
        rec.get("status") == "completed" and config_compatible(rec, _config(source_hash="hash-beta"))
    )


# ---------------------------------------------------------------------------
# 9. Changed model/provider configuration invalidates incompatible checkpoints.
# ---------------------------------------------------------------------------


def test_changed_model_provider_invalidates_checkpoint(tmp_path):
    output_dir = str(tmp_path / "checkpoints")
    pages = fx.make_pages(["1. Scope of Work\nThe contractor shall provide a portal.\n"])
    sections = _sections(pages)
    section = sections[0]
    outcome = SectionExtractionOutcome(
        section_title=section.title, section_path=section.path, pages=[1],
        status="completed", items=[_item("x")],
    )
    key = section_key_for(section)

    save_section_checkpoint(
        output_dir, DOC_ID, key, section, outcome,
        attempt={"status": "completed", "error": None, "timestamp": "t", "attempt": "original"},
        config=_config(provider=PROVIDER_NAME, model="model-v1"),
    )
    rec = load_section_checkpoint(output_dir, DOC_ID, key)
    assert config_compatible(rec, _config(provider=PROVIDER_NAME, model="model-v1")) is True
    assert config_compatible(rec, _config(provider=PROVIDER_NAME, model="model-v2")) is False
    assert config_compatible(rec, _config(provider="LiteLLMProvider", model="model-v1")) is False
    assert config_compatible(rec, _config(provider="OtherProvider", model="model-v1")) is False


# ---------------------------------------------------------------------------
# 10. Duplicate section identifiers are rejected or handled safely.
# ---------------------------------------------------------------------------


def test_duplicate_section_identifiers_handled_safely(tmp_path):
    output_dir = str(tmp_path / "checkpoints")
    section = Section(
        title="Scope of Work", path="1", level=1, start_page=1, end_page=1,
        page_numbers=[1], text="The contractor shall provide a portal.",
        element_count=1, elements=[],
    )
    outcome_ok = SectionExtractionOutcome(
        section_title="Scope of Work", section_path="1", pages=[1],
        status="completed", items=[_item("portal")],
    )
    outcome_fail = SectionExtractionOutcome(
        section_title="Scope of Work", section_path="1", pages=[1],
        status="failed", error="mock failure",
    )
    key = section_key_for(section)

    # Two attempts under the same (duplicate) section identifier must not
    # crash and must preserve both attempt records.
    save_section_checkpoint(
        output_dir, DOC_ID, key, section, outcome_ok,
        attempt={"status": "completed", "error": None, "timestamp": "t1", "attempt": "original"},
        config=_config(),
    )
    save_section_checkpoint(
        output_dir, DOC_ID, key, section, outcome_fail,
        attempt={"status": "failed", "error": "mock failure", "timestamp": "t2", "attempt": "retry"},
        config=_config(),
    )

    rec = load_section_checkpoint(output_dir, DOC_ID, key)
    assert rec is not None
    assert len(rec["attempts"]) == 2
    assert rec["attempts"][0]["attempt"] == "original"
    assert rec["attempts"][1]["attempt"] == "retry"
