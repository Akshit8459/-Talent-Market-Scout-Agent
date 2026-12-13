
"""Evidence sufficiency validation and retry/empty-result routing."""

import logging

from scout.config import MAX_RETRIES, MIN_POSTINGS
from scout.state import ScoutState


logger = logging.getLogger(__name__)


def validate_evidence_node(state: ScoutState) -> dict:
    """
    Validate the normalized evidence set.

    The retry counter is controlled by the search-planning workflow.
    This node only determines whether further broadening is necessary.
    """

    postings = state.get("deduped_postings", [])
    broadening_attempt = state.get("broadening_attempt", 0)

    if broadening_attempt < 0:
        raise ValueError("broadening_attempt cannot be negative")

    if not isinstance(postings, list):
        raise TypeError("deduped_postings must be a list")

    posting_ids = [posting.id for posting in postings]

    if len(posting_ids) != len(set(posting_ids)):
        raise ValueError(
            "Evidence integrity failure: duplicate posting IDs "
            "remain after deduplication."
        )

    invalid_count = sum(
        1
        for posting in postings
        if not posting.title.strip()
        or not posting.company.strip()
        or not posting.location.strip()
    )

    if invalid_count:
        raise ValueError(
            f"Evidence integrity failure: {invalid_count} "
            "postings have missing identifying fields."
        )

    evidence_count = len(postings)

    # Search exhaustion means the configured broadening ladder
    # has reached its final attempt while evidence is still sparse.
    search_exhausted = (
        evidence_count < MIN_POSTINGS
        and broadening_attempt >= MAX_RETRIES
    )

    assumptions: list[str] = []

    if evidence_count == 0:
        assumptions.append(
            "No relevant unique postings were available after normalization."
        )

    elif evidence_count < MIN_POSTINGS:
        if search_exhausted:
            assumptions.append(
                f"Only {evidence_count} relevant unique postings were found "
                f"after {broadening_attempt} broadening attempts. "
                "The market sample is below the configured minimum "
                f"of {MIN_POSTINGS}."
            )
        else:
            assumptions.append(
                f"Only {evidence_count} relevant unique postings are "
                "currently available; additional search broadening is needed."
            )

    logger.info(
        "Evidence validation: %d postings, attempt %d, exhausted=%s",
        evidence_count,
        broadening_attempt,
        search_exhausted,
    )

    return {
        "search_exhausted": search_exhausted,
        "assumptions": assumptions,
    }


def route_after_evidence(state: ScoutState) -> str:
    """
    Route after evidence validation.

    Return values must match the conditional-edge names in graph.py.
    """

    evidence_count = len(state.get("deduped_postings", []))
    broadening_attempt = state.get("broadening_attempt", 0)

    if evidence_count >= MIN_POSTINGS:
        return "analyze"

    if broadening_attempt < MAX_RETRIES:
        return "retry_search"

    if evidence_count == 0:
        return "empty_evidence"

    # Sparse but nonzero evidence is still useful.
    # Continue analysis with an explicit limitation.
    return "analyze"


def empty_evidence_node(state: ScoutState) -> dict:
    """
    Produce deterministic empty facts when no usable postings exist.

    No salary, employer, skill or hiring claims are fabricated.
    """

    limitations = [
        "No relevant unique job postings were available for analysis.",
        "Compensation percentiles cannot be calculated.",
        "Employer and skill demand cannot be estimated.",
        "The market outlook cannot be inferred from an empty sample.",
    ]

    existing_assumptions = list(state.get("assumptions", []))

    if not state.get("search_exhausted", False):
        limitations.append(
            "The search ended without reaching the configured evidence threshold."
        )

    aggregated_facts = {
        "total_postings": 0,
        "recent_postings_7d": 0,
        "top_employers": [],
        "compensation": None,
        "top_skills": [],
        "insights": [],
        "evidence_status": "empty",
        "confidence": "Low",
        "limitations": limitations,
        "supporting_posting_ids": [],
    }

    return {
        "aggregated_facts": aggregated_facts,
        "assumptions": [
            "An empty-evidence fallback was generated; no market "
            "statistics or unsupported claims were produced."
        ],
    }
