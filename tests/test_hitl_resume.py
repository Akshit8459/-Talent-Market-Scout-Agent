
from unittest.mock import patch

from scout.nodes.clarify import clarify_node, validate_answers


QUESTIONS = [
    "Which engineering discipline do you mean?",
    "Which city in Texas should the search cover?",
]


def make_state(**overrides):
    state = {
        "raw_request": "Engineer, Texas",
        "pending_questions": QUESTIONS,
        "clarification_rounds": 0,
        "clarification_qa": [],
        "assumptions": [],
    }
    state.update(overrides)
    return state


def test_case_1_interrupt_receives_pending_questions():
    payload = {
        "answers": {
            QUESTIONS[0]: "Backend Engineer",
            QUESTIONS[1]: "Austin",
        }
    }

    with patch("scout.nodes.clarify.interrupt", return_value=payload) as pause:
        result = clarify_node(make_state())

    pause.assert_called_once_with(
        {
            "type": "clarification",
            "questions": QUESTIONS,
        }
    )
    assert len(result["clarification_qa"]) == 2


def test_case_2_single_string_answer_for_one_question():
    answers, warnings = validate_answers(
        "Backend Engineer",
        ["Which engineering discipline do you mean?"],
    )

    assert answers == {
        "Which engineering discipline do you mean?": "Backend Engineer"
    }
    assert warnings == []


def test_case_3_mapping_answers_are_normalized():
    answers, warnings = validate_answers(
        {
            "answers": {
                QUESTIONS[0]: "Backend Engineer",
                QUESTIONS[1]: "Austin",
            }
        },
        QUESTIONS,
    )

    assert answers[QUESTIONS[0]] == "Backend Engineer"
    assert answers[QUESTIONS[1]] == "Austin"
    assert warnings == []


def test_case_4_positional_answers_follow_question_order():
    answers, warnings = validate_answers(
        ["Backend Engineer", "Austin"],
        QUESTIONS,
    )

    assert answers == {
        QUESTIONS[0]: "Backend Engineer",
        QUESTIONS[1]: "Austin",
    }
    assert warnings == []


def test_case_5_malformed_payload_is_handled():
    answers, warnings = validate_answers(
        {"answers": 12345},
        QUESTIONS,
    )

    assert answers == {}
    assert warnings


def test_case_6_repeated_resume_data_is_idempotent():
    existing = [
        {
            "question": QUESTIONS[0],
            "answer": "Backend Engineer",
        }
    ]

    payload = {
        "answers": {
            QUESTIONS[0]: "Backend Engineer",
            QUESTIONS[1]: "Austin",
        }
    }

    with patch("scout.nodes.clarify.interrupt", return_value=payload):
        first = clarify_node(
            make_state(clarification_qa=existing)
        )

    with patch("scout.nodes.clarify.interrupt", return_value=payload):
        second = clarify_node(
            make_state(
                clarification_qa=first["clarification_qa"],
                clarification_rounds=first["clarification_rounds"],
            )
        )

    assert len(first["clarification_qa"]) == 2
    assert len(second["clarification_qa"]) == 2
    assert {
        item["question"]: item["answer"]
        for item in second["clarification_qa"]
    } == {
        QUESTIONS[0]: "Backend Engineer",
        QUESTIONS[1]: "Austin",
    }


def test_clarification_round_is_capped_at_one():
    with patch(
        "scout.nodes.clarify.interrupt",
        return_value={"answers": {}},
    ):
        result = clarify_node(
            make_state(clarification_rounds=1)
        )

    assert result["clarification_rounds"] == 1
