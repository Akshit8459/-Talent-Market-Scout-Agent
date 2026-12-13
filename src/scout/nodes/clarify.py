
"""Human-in-the-loop clarification node for LangGraph."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langgraph.types import interrupt

from scout.state import ScoutState


def validate_answers(
    payload: Any,
    questions: list[str],
) -> tuple[dict[str, str], list[str]]:
    """
    Normalize a LangGraph resume payload into question -> answer pairs.

    Accepted payload formats:

    1. {"answers": {"question": "answer"}}
    2. {"answers": [{"question": "...", "answer": "..."}]}
    3. {"question": "answer"}
    4. ["answer 1", "answer 2"] (same order as questions)
    5. "answer" (when exactly one question was asked)

    Missing, malformed, or vague answers are left for the validation node
    to resolve using documented defaults.
    """
    warnings: list[str] = []
    normalized: dict[str, str] = {}

    if isinstance(payload, str):
        if len(questions) == 1:
            normalized[questions[0]] = payload.strip()
        else:
            warnings.append(
                "A single text answer was received for multiple questions; "
                "unmatched questions will use documented defaults."
            )
        return normalized, warnings

    if isinstance(payload, Mapping):
        answers = payload.get("answers", payload)

        if isinstance(answers, Mapping):
            for question, answer in answers.items():
                if not isinstance(question, str):
                    warnings.append("Ignored an answer with a non-string question key.")
                    continue

                if isinstance(answer, (str, int, float)):
                    normalized[question.strip()] = str(answer).strip()
                else:
                    warnings.append(
                        f"Ignored malformed answer for question '{question}'."
                    )

        elif isinstance(answers, list):
            for item in answers:
                if not isinstance(item, Mapping):
                    warnings.append("Ignored a malformed answer entry.")
                    continue

                question = item.get("question")
                answer = item.get("answer")

                if isinstance(question, str) and isinstance(
                    answer, (str, int, float)
                ):
                    normalized[question.strip()] = str(answer).strip()
                else:
                    warnings.append("Ignored an answer entry with invalid fields.")

        else:
            warnings.append("The resume payload contained an unsupported answers format.")

    elif isinstance(payload, list):
        for index, answer in enumerate(payload):
            if index >= len(questions):
                warnings.append("Ignored extra answers beyond the questions asked.")
                break

            if isinstance(answer, (str, int, float)):
                normalized[questions[index]] = str(answer).strip()
            else:
                warnings.append(f"Ignored malformed answer at position {index + 1}.")

    else:
        warnings.append(
            "The resume payload was malformed; unanswered questions "
            "will use documented defaults."
        )

    return normalized, warnings


def clarify_node(state: ScoutState) -> dict:
    """Pause for human clarification, then validate and merge the answers."""

    # Keep this as the first executable statement.
    resume_payload = interrupt(
        {
            "type": "clarification",
            "questions": state.get("pending_questions", []),
        }
    )

    questions = state.get("pending_questions", [])

    new_answers, warnings = validate_answers(
        payload=resume_payload,
        questions=questions,
    )

    # Merge by question key so a repeated answer cannot create duplicate records.
    merged_answers: dict[str, dict[str, str]] = {}

    for item in state.get("clarification_qa", []):
        question = item.get("question")
        answer = item.get("answer")

        if isinstance(question, str) and isinstance(answer, str):
            merged_answers[question] = {
                "question": question,
                "answer": answer,
            }

    for question, answer in new_answers.items():
        merged_answers[question] = {
            "question": question,
            "answer": answer,
        }

    assumptions = [
        f"Clarification warning: {warning}"
        for warning in warnings
    ]

    # The workflow permits only one clarification round.
    next_round = min(state.get("clarification_rounds", 0) + 1, 1)

    return {
        "clarification_qa": list(merged_answers.values()),
        "clarification_rounds": next_round,
        "pending_questions": [],
        "assumptions": assumptions,
    }
