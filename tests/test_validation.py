
from scout.nodes.validate_request import (
    route_after_validation,
    validate_request_node,
)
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


def make_state(intent, **overrides):
    state = {
        "raw_request": "test request",
        "parsed_intent": intent,
        "clarification_rounds": 0,
        "clarification_qa": [],
        "pending_questions": [],
        "assumptions": [],
    }
    state.update(overrides)
    return state


def test_clear_request_skips_clarification():
    result = validate_request_node(
        make_state(make_intent())
    )

    assert result["parsed_intent"].is_ambiguous is False
    assert result["pending_questions"] == []
    assert route_after_validation(
        {**make_state(make_intent()), **result}
    ) == "plan_search_node"


def test_generic_role_triggers_clarification():
    result = validate_request_node(
        make_state(make_intent(role="Engineer"))
    )

    assert result["parsed_intent"].is_ambiguous is True
    assert result["pending_questions"]
    assert any(
        "discipline" in question.lower()
        for question in result["pending_questions"]
    )

    assert route_after_validation(
        {**make_state(make_intent(role="Engineer")), **result}
    ) == "clarify_node"


def test_broad_location_triggers_clarification():
    result = validate_request_node(
        make_state(make_intent(location="Texas"))
    )

    assert result["parsed_intent"].is_ambiguous is True
    assert any(
        "city" in question.lower() or "region" in question.lower()
        for question in result["pending_questions"]
    )


def test_role_and_location_questions_are_both_generated():
    result = validate_request_node(
        make_state(make_intent(role="Engineer", location="Texas"))
    )

    assert len(result["pending_questions"]) == 2


def test_specific_role_and_city_do_not_trigger_clarification():
    result = validate_request_node(
        make_state(
            make_intent(role="Backend Engineer", location="Austin, Texas")
        )
    )

    assert result["parsed_intent"].is_ambiguous is False
    assert result["pending_questions"] == []


def test_vague_role_answer_uses_documented_default():
    intent = make_intent(role="Engineer")

    result = validate_request_node(
        make_state(
            intent,
            clarification_rounds=1,
            clarification_qa=[
                {
                    "question": (
                        "Which engineering or professional discipline do you mean "
                        "(for example, Software Engineer, Data Engineer, or Civil Engineer)?"
                    ),
                    "answer": "Any",
                }
            ],
        )
    )

    assert result["parsed_intent"].role == "Software Engineer"
    assert result["parsed_intent"].is_ambiguous is False
    assert any("defaulted" in item.lower() for item in result["assumptions"])


def test_vague_location_answer_uses_region_wide_default():
    intent = make_intent(location="Texas")

    result = validate_request_node(
        make_state(
            intent,
            clarification_rounds=1,
            clarification_qa=[
                {
                    "question": (
                        "Which city or region in Texas should the search focus on, "
                        "or should it cover the entire region?"
                    ),
                    "answer": "Not sure",
                }
            ],
        )
    )

    assert "Texas" in result["parsed_intent"].location
    assert "region-wide" in result["parsed_intent"].location
    assert result["parsed_intent"].is_ambiguous is False


def test_specific_clarification_answers_update_intent():
    intent = make_intent(role="Engineer", location="Texas")

    result = validate_request_node(
        make_state(
            intent,
            clarification_rounds=1,
            clarification_qa=[
                {
                    "question": (
                        "Which engineering or professional discipline do you mean "
                        "(for example, Software Engineer, Data Engineer, or Civil Engineer)?"
                    ),
                    "answer": "Backend Engineer",
                },
                {
                    "question": (
                        "Which city or region in Texas should the search focus on, "
                        "or should it cover the entire region?"
                    ),
                    "answer": "Austin",
                },
            ],
        )
    )

    assert result["parsed_intent"].role == "Backend Engineer"
    assert result["parsed_intent"].location == "Austin"
    assert result["parsed_intent"].is_ambiguous is False
