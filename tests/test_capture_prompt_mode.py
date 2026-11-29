"""Tests for CAPTURE_ANALYSIS_PROMPT_MODE (full vs. mentat-capture)."""

from unittest.mock import MagicMock

from mentat.core import ai, config
from mentat.core.prompts import (
    _CAPTURE_ANALYSIS_MENTAT_CAPTURE_PROMPT,
    _CAPTURE_ANALYSIS_PROMPT_TEMPLATE,
    get_capture_analysis_prompt,
)


def test_default_prompt_mode_returns_full_template():
    assert get_capture_analysis_prompt() == _CAPTURE_ANALYSIS_PROMPT_TEMPLATE
    assert get_capture_analysis_prompt(prompt_mode="full") == _CAPTURE_ANALYSIS_PROMPT_TEMPLATE
    assert get_capture_analysis_prompt(prompt_mode="unknown") == _CAPTURE_ANALYSIS_PROMPT_TEMPLATE


def test_mentat_capture_prompt_mode_returns_compact_template():
    prompt = get_capture_analysis_prompt(prompt_mode="mentat-capture")
    assert prompt == _CAPTURE_ANALYSIS_MENTAT_CAPTURE_PROMPT
    assert len(prompt) < len(_CAPTURE_ANALYSIS_PROMPT_TEMPLATE) // 4


def test_mentat_capture_prompt_mode_preserves_user_hint():
    prompt = get_capture_analysis_prompt(user_hint="idea", prompt_mode="mentat-capture")
    assert prompt.startswith("The user has specified this is a 'idea'.")
    assert _CAPTURE_ANALYSIS_MENTAT_CAPTURE_PROMPT in prompt


def test_analyze_capture_content_uses_configured_prompt_mode(monkeypatch):
    captured_messages = []

    def fake_complete_json(client, model, messages, **kwargs):
        captured_messages.append(messages)
        return {
            "type": "status",
            "urls": [],
            "enhanced_content": "Testing compact capture prompt.",
            "summary": "",
            "themes": ["testing", "mentat"],
            "actionable_items": [],
            "entities": {},
            "confidence": 0.9,
        }

    monkeypatch.setattr(config, "CAPTURE_ANALYSIS_PROMPT_MODE", "mentat-capture")
    monkeypatch.setattr(ai, "complete_json", fake_complete_json)
    monkeypatch.setattr(ai, "log_llm_interaction", lambda **kwargs: None)

    result = ai.analyze_capture_content(
        "Testing compact capture prompt.",
        model="mentat-capture",
        client=MagicMock(),
    )

    assert result["type"] == "status"
    assert len(captured_messages) == 1
    assert captured_messages[0][0]["content"] == _CAPTURE_ANALYSIS_MENTAT_CAPTURE_PROMPT


def test_extract_structured_entities_wraps_question_input(monkeypatch):
    captured_messages = []

    def fake_complete_json(client, model, messages, **kwargs):
        captured_messages.append(messages)
        return {
            "people": ["Mike Duncan"],
            "projects": ["History of Rome"],
            "concepts": ["Pax Romana"],
        }

    monkeypatch.setattr(ai, "complete_json", fake_complete_json)
    monkeypatch.setattr(ai, "_cache_get", lambda key: None)
    monkeypatch.setattr(ai, "_cache_set", lambda key, val: None)

    question = "What did Mike Duncan say about the Pax Romana in History of Rome?"
    entities = ai.extract_structured_entities(question, client=MagicMock())

    assert entities["people"] == ["Mike Duncan"]
    assert entities["projects"] == ["History of Rome"]
    assert len(captured_messages) == 1
    user_msg = captured_messages[0][1]["content"]
    assert "do not answer any questions" in user_msg
    assert question in user_msg
