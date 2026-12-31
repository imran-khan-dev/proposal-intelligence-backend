def test_prompt_contains_classification_decision_rules():
    from app.modules.rfp.section_extraction import _SYSTEM_PROMPT

    assert "Decision boundaries:" in _SYSTEM_PROMPT
    assert "Vendor shall describe/state/identify/provide evidence" in _SYSTEM_PROMPT
    assert "The scope includes X" in _SYSTEM_PROMPT or "The scope includes" in _SYSTEM_PROMPT
    for t in ["requirement:", "deliverable:", "submission_requirement:", "evaluation_criterion:"]:
        assert t in _SYSTEM_PROMPT
    # FedRAMP example should be requirement, not submission_requirement
    assert "FedRAMP authorization" in _SYSTEM_PROMPT
    assert "item_type=requirement, actionability=actionable, category=compliance" in _SYSTEM_PROMPT