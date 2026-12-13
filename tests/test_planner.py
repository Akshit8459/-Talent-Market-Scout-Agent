
from unittest.mock import MagicMock, patch

import pytest

from scout.nodes import planner
from scout.state import ParsedIntent


def make_state(attempt):
    return {
        "raw_request": "Data Analyst, Bangalore",
        "parsed_intent": ParsedIntent(
            role="Data Analyst",
            location="Bangalore",
            seniority="unknown",
            work_mode="any",
            employment_type="any",
            target_currency="INR",
            is_ambiguous=False,
            ambiguity_reason=None,
            clarifying_questions=[],
        ),
        "broadening_attempt": attempt,
        "search_exhausted": False,
        "assumptions": [],
    }


@pytest.mark.parametrize(
    ("attempt", "expected_days"),
    [
        (0, 30),
        (1, 60),
        (2, 90),
    ],
)
def test_planner_uses_deterministic_days_back(attempt, expected_days):
    result = planner.plan_search_node(make_state(attempt))

    assert result["search_plan"].days_back == expected_days


def test_planner_attempt_zero_preserves_original_location():
    result = planner.plan_search_node(make_state(0))

    assert result["search_plan"].location_query == "Bangalore"


def test_planner_attempts_expand_title_variants():
    attempt_0 = planner.plan_search_node(make_state(0))["search_plan"]
    attempt_1 = planner.plan_search_node(make_state(1))["search_plan"]
    attempt_2 = planner.plan_search_node(make_state(2))["search_plan"]

    assert len(attempt_1.title_variants) >= len(attempt_0.title_variants)
    assert len(attempt_2.title_variants) >= len(attempt_1.title_variants)


def test_planner_attempts_are_capped_at_two():
    result = planner.plan_search_node(make_state(3))

    assert result["search_plan"].days_back == 90


def test_planner_does_not_mutate_input_state():
    state = make_state(0)
    original_attempt = state["broadening_attempt"]

    planner.plan_search_node(state)

    assert state["broadening_attempt"] == original_attempt


def test_approval_node_interrupts_when_enabled(monkeypatch):
    monkeypatch.setattr(planner, "ENABLE_PLAN_APPROVAL", True)

    state = make_state(0)
    state["search_plan"] = planner.plan_search_node(state)["search_plan"]

    with patch(
        "scout.nodes.planner.interrupt",
        return_value={"approved": True},
    ) as pause:
        result = planner.approve_plan_node(state)

    pause.assert_called_once()
    assert result is not None


def test_approval_node_skips_when_disabled(monkeypatch):
    monkeypatch.setattr(planner, "ENABLE_PLAN_APPROVAL", False)

    state = make_state(0)
    state["search_plan"] = planner.plan_search_node(state)["search_plan"]

    result = planner.approve_plan_node(state)

    assert result == {}
