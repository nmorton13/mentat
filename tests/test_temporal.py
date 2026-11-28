from datetime import datetime

import pytest

from mentat.chat import temporal


class FixedDateTime:
    """Datetime shim for deterministic tests."""

    fixed_now = None

    @classmethod
    def now(cls):
        return cls.fixed_now


@pytest.mark.parametrize(
    "fixed_now,expected_start,expected_end",
    [
        (datetime(2025, 11, 15), "2025-06-01", "2025-08-31"),
        (datetime(2025, 2, 10), "2024-06-01", "2024-08-31"),
    ],
)
def test_last_summer_resolves_to_most_recent_season(monkeypatch, fixed_now, expected_start, expected_end):
    FixedDateTime.fixed_now = fixed_now
    monkeypatch.setattr(temporal, "datetime", FixedDateTime)

    result = temporal.extract_temporal_intent("What did I do last summer?", client=object())

    assert result["has_temporal_intent"] is True
    assert result["start_date"] == expected_start
    assert result["end_date"] == expected_end


def test_temporal_thinking_retrospective_is_treated_as_generic(monkeypatch):
    FixedDateTime.fixed_now = datetime(2026, 6, 30)
    monkeypatch.setattr(temporal, "datetime", FixedDateTime)

    result = temporal.extract_temporal_intent("What was I thinking about last month?", client=object())

    assert result["has_temporal_intent"] is True
    assert result["query_without_temporal"] == ""


def test_non_temporal_query_skips_ai_fallback(monkeypatch):
    from mentat.core import ai as core_ai

    def fail_if_called(*args, **kwargs):
        raise AssertionError("extract_temporal_intent_ai should not be called for non-temporal queries")

    monkeypatch.setattr(core_ai, "extract_temporal_intent_ai", fail_if_called)

    result = temporal.extract_temporal_intent("What do I think about Rust ownership?", client=object())

    assert result["has_temporal_intent"] is False
    assert result["query_without_temporal"] == "What do I think about Rust ownership?"


def test_complex_temporal_query_still_uses_ai_fallback(monkeypatch):
    from mentat.core import ai as core_ai

    called = []

    def fake_ai(query, model=None, client=None):
        called.append(query)
        return {
            "has_temporal_intent": True,
            "start_date": "2025-11-20",
            "end_date": "2025-11-30",
            "temporal_context": "around Thanksgiving",
            "query_without_temporal": "dinner plans",
            "confidence": 0.9,
        }

    monkeypatch.setattr(core_ai, "extract_temporal_intent_ai", fake_ai)

    result = temporal.extract_temporal_intent("What were my dinner plans around Thanksgiving?", client=object())

    assert called == ["What were my dinner plans around Thanksgiving?"]
    assert result["has_temporal_intent"] is True
    assert result["start_date"] == "2025-11-20"
