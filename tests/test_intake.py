
from unittest.mock import MagicMock

import pytest

from scout.nodes import intake
from scout.state import ParsedIntent


def make_intent(**overrides):
    data = {
        "role": "Data Analyst",
        "location": "Bangalore",
        "seniority": "unknown",
        "work_mode": "any",
        "employment_type": "any",
        "target_currency": "INR",
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "clarifying_questions": [],
    }
    data.update(overrides)
    return ParsedIntent.model_validate(data)


def mock_structured_llm(monkeypatch, result):
    structured = MagicMock()
    structured.invoke.return_value = result

    retry_wrapper = MagicMock()
    retry_wrapper.return_value = structured

    llm = MagicMock()
    llm.with_structured_output.return_value.with_retry.return_value = structured

    monkeypatch.setattr(intake, "get_llm", lambda: llm)
    return llm, structured


def test_intake_extracts_clear_request(monkeypatch):
    expected = make_intent()
    mock_structured_llm(monkeypatch, expected)

    result = intake.intake_node({"raw_request": "Data Analyst, Bangalore"})

    assert result["parsed_intent"].role == "Data Analyst"
    assert result["parsed_intent"].location == "Bangalore"
    assert result["parsed_intent"].is_ambiguous is False


def test_intake_extracts_ambiguous_request(monkeypatch):
    expected = make_intent(
        role="Engineer",
        location="Texas",
        is_ambiguous=True,
        ambiguity_reason="Role and location need clarification.",
        clarifying_questions=[
            "Which engineering discipline do you mean?",
            "Which city in Texas should the search cover?",
        ],
    )
    mock_structured_llm(monkeypatch, expected)

    result = intake.intake_node({"raw_request": "Engineer, Texas"})

    assert result["parsed_intent"].is_ambiguous is True
    assert len(result["parsed_intent"].clarifying_questions) == 2


def test_intake_rejects_empty_request():
    with pytest.raises(ValueError, match="raw_request"):
        intake.intake_node({"raw_request": "   "})


def test_intake_uses_structured_output_and_retry(monkeypatch):
    expected = make_intent()
    llm, structured = mock_structured_llm(monkeypatch, expected)

    intake.intake_node({"raw_request": "Data Analyst, Bangalore"})

    llm.with_structured_output.assert_called_once_with(ParsedIntent)
    llm.with_structured_output.return_value.with_retry.assert_called_once()
    structured.invoke.assert_called_once()
