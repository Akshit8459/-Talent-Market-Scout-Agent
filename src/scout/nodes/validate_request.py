
"""Deterministic validation and clarification routing for hiring requests."""

from __future__ import annotations

import re
from typing import Any

from scout.state import ParsedIntent, ScoutState


GENERIC_ROLES = {
    "engineer",
    "developer",
    "manager",
    "analyst",
}

BROAD_LOCATIONS = {
    "texas",
    "california",
    "new york",
    "india",
    "united states",
    "usa",
    "uk",
    "united kingdom",
    "remote",
}

VAGUE_ANSWERS = {
    "",
    "any",
    "anything",
    "either",
    "not sure",
    "unsure",
    "no preference",
    "doesn't matter",
    "does not matter",
    "whatever",
}

DEFAULT_ROLE = "Software Engineer"


def _normalize(value: str | None) -> str:
    """Normalize text for deterministic comparisons."""
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _is_generic_role(role: str) -> bool:
    """Return True when the role does not identify a professional domain."""
    normalized = _normalize(role)
    return normalized in GENERIC_ROLES


def _is_broad_location(location: str) -> bool:
    """Return True when the location lacks a sufficiently precise scope."""
    normalized = _normalize(location)

    if normalized in BROAD_LOCATIONS:
        return True

    # A broad region followed by a country/state descriptor is still broad.
    broad_patterns = (
        r"^(all of )?texas(, usa)?$",
        r"^(all of )?california(, usa)?$",
        r"^(all of )?india$",
        r"^(anywhere in )?(the )?united states$",
        r"^(anywhere in )?the uk$",
    )
    return any(re.match(pattern, normalized) for pattern in broad_patterns)


def _answer_for_question(
    question: str,
    clarification_qa: list[dict[str, str]],
) -> str | None:
    """Find the latest answer associated with a question."""
    normalized_question = _normalize(question)

    for item in reversed(clarification_qa):
        if _normalize(item.get("question")) == normalized_question:
            return item.get("answer", "").strip()

    return None


def _apply_clarification_answers(
    intent: ParsedIntent,
    clarification_qa: list[dict[str, str]],
) -> ParsedIntent:
    """
    Apply explicit clarification answers to the relevant intent fields.

    Vague answers are deliberately not applied here. The default-resolution
    stage handles them after the single clarification round.
    """
    updates: dict[str, Any] = {}

    for item in clarification_qa:
        question = _normalize(item.get("question"))
        answer = (item.get("answer") or "").strip()

        if _normalize(answer) in VAGUE_ANSWERS:
            continue

        if any(
            term in question
            for term in ("engineering discipline", "type of engineer", "role")
        ):
            # Preserve the user's answer while making a generic title usable.
            if _is_generic_role(intent.role):
                updates["role"] = answer

        elif any(
            term in question
            for term in ("city", "region", "location", "where")
        ):
            updates["location"] = answer

        elif "seniority" in question or "experience level" in question:
            updates["seniority"] = answer

        elif "work mode" in question or "remote, hybrid" in question:
            normalized_answer = _normalize(answer)
            if normalized_answer in {"remote", "hybrid", "onsite", "any"}:
                updates["work_mode"] = normalized_answer

        elif "employment type" in question or "contract type" in question:
            normalized_answer = _normalize(answer).replace("-", "_").replace(" ", "_")
            if normalized_answer in {
                "full_time",
                "contract",
                "part_time",
                "any",
            }:
                updates["employment_type"] = normalized_answer

    return intent.model_copy(update=updates) if updates else intent


def validate_request_node(state: ScoutState) -> dict:
    """
    Apply deterministic ambiguity rules and resolve defaults after one
    clarification round.

    The graph should route back through this node after clarify_node resumes.
    """
    intent = state.get("parsed_intent")

    if intent is None:
        raise ValueError("parsed_intent is required before request validation.")

    clarification_rounds = state.get("clarification_rounds", 0)
    clarification_qa = state.get("clarification_qa", [])
    assumptions: list[str] = []

    # Apply any valid human answers before checking for remaining ambiguity.
    intent = _apply_clarification_answers(intent, clarification_qa)

    ambiguous_role = _is_generic_role(intent.role)
    broad_location = _is_broad_location(intent.location)

    questions: list[str] = []

    if ambiguous_role:
        questions.append(
            "Which engineering or professional discipline do you mean "
            "(for example, Software Engineer, Data Engineer, or Civil Engineer)?"
            if _normalize(intent.role) == "engineer"
            else f"What specific domain or specialization do you mean by '{intent.role}'?"
        )

    if broad_location:
        questions.append(
            f"Which city or region in {intent.location} should the search focus on, "
            "or should it cover the entire region?"
        )

    # First pass: ask targeted questions and pause for human input.
    if questions and clarification_rounds < 1:
        updated_intent = intent.model_copy(
            update={
                "is_ambiguous": True,
                "ambiguity_reason": (
                    "The role title and/or geographic scope needs clarification."
                ),
                "clarifying_questions": questions[:3],
            }
        )

        return {
            "parsed_intent": updated_intent,
            "pending_questions": questions[:3],
        }

    # The single clarification round has been used. Resolve anything still vague.
    if clarification_rounds >= 1:
        if ambiguous_role:
            original_role = intent.role
            intent = intent.model_copy(update={"role": DEFAULT_ROLE})
            assumptions.append(
                f"Role '{original_role}' remained ambiguous after clarification; "
                f"defaulted to '{DEFAULT_ROLE}'."
            )

        if broad_location:
            original_location = intent.location
            intent = intent.model_copy(
                update={"location": f"{original_location} (statewide/region-wide)"}
            )
            assumptions.append(
                f"Location '{original_location}' remained broad after clarification; "
                "the search will cover the full stated region."
            )

    updated_intent = intent.model_copy(
        update={
            "is_ambiguous": False,
            "ambiguity_reason": None,
            "clarifying_questions": [],
        }
    )

    return {
        "parsed_intent": updated_intent,
        "pending_questions": [],
        "assumptions": assumptions,
    }


def route_after_validation(state: ScoutState) -> str:
    """Route ambiguous first-pass requests to HITL clarification."""
    intent = state.get("parsed_intent")

    if (
        intent is not None
        and intent.is_ambiguous
        and state.get("clarification_rounds", 0) < 1
    ):
        return "clarify_node"

    return "plan_search_node"
