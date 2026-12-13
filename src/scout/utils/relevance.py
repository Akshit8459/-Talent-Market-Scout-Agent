
"""Deterministic relevance scoring for job postings."""

import re
from typing import Iterable

from scout.state import JobPosting, ParsedIntent


WEIGHTS = {
    "title": 0.40,
    "location": 0.25,
    "seniority": 0.15,
    "work_mode": 0.10,
    "employment_type": 0.10,
}

MIN_RELEVANCE_SCORE = 0.50

STOPWORDS = {
    "and", "or", "the", "of", "for", "in", "at", "to",
    "a", "an", "with", "job", "jobs",
}

SENIORITY_TERMS = {
    "junior": {"junior", "jr", "entry", "entry-level", "graduate"},
    "mid": {"mid", "mid-level", "intermediate"},
    "senior": {"senior", "sr", "experienced"},
    "staff": {"staff", "principal"},
    "lead": {"lead", "leader", "head"},
}


def _normalize(value: str | None) -> str:
    """Normalize text for deterministic comparisons."""
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _tokens(value: str | None) -> set[str]:
    return {
        token
        for token in _normalize(value).split()
        if token not in STOPWORDS
    }


def _title_score(role: str, title: str) -> tuple[float, bool]:
    """
    Return (score, hard_gate_passed).

    The hard gate requires at least one meaningful shared role token.
    """
    role_tokens = _tokens(role)
    title_tokens = _tokens(title)

    if not role_tokens or not title_tokens:
        return 0.0, False

    shared = role_tokens & title_tokens

    if not shared:
        return 0.0, False

    # Recall-oriented score: extra seniority or specialization words
    # in the posting title do not heavily penalize a valid match.
    score = len(shared) / len(role_tokens)
    return min(score, 1.0), True


def _location_score(target: str, actual: str) -> float:
    target_norm = _normalize(target)
    actual_norm = _normalize(actual)

    if not target_norm or not actual_norm:
        return 0.5

    if target_norm == actual_norm:
        return 1.0

    if target_norm in actual_norm or actual_norm in target_norm:
        return 0.9

    target_tokens = _tokens(target)
    actual_tokens = _tokens(actual)

    if target_tokens and actual_tokens:
        overlap = target_tokens & actual_tokens
        if overlap:
            return len(overlap) / len(target_tokens)

    # Remote requests can match postings that explicitly say remote.
    if "remote" in target_norm and "remote" in actual_norm:
        return 1.0

    return 0.0


def _seniority_score(
    target: str | None,
    title: str,
    description: str,
) -> float:
    if not target:
        return 1.0

    target_norm = _normalize(target)
    target_terms = SENIORITY_TERMS.get(
        target_norm,
        {target_norm},
    )

    text = _normalize(f"{title} {description}")

    if any(_normalize(term) in text for term in target_terms):
        return 1.0

    # Absence of an explicit seniority label is neutral, not a rejection.
    return 0.5


def _work_mode_score(target: str, actual: str, text: str) -> float:
    if target == "any":
        return 1.0

    actual_norm = _normalize(actual)
    text_norm = _normalize(text)

    if actual == "unknown":
        if target in text_norm:
            return 1.0
        return 0.5

    if actual == target:
        return 1.0

    if target == "remote" and "remote" in text_norm:
        return 1.0

    return 0.0


def _employment_score(target: str, actual: str) -> float:
    if target == "any":
        return 1.0

    if actual == "unknown":
        return 0.5

    return 1.0 if target == actual else 0.0


def score_posting(
    posting: JobPosting,
    intent: ParsedIntent,
) -> tuple[float, list[str]]:
    """Calculate a deterministic relevance score in [0.0, 1.0]."""

    title_score, title_passed = _title_score(
        intent.role,
        posting.title,
    )

    if not title_passed:
        return 0.0, ["Rejected by title hard-gate"]

    location_score = _location_score(
        intent.location,
        posting.location,
    )

    seniority_score = _seniority_score(
        intent.seniority,
        posting.title,
        posting.description,
    )

    work_mode_score = _work_mode_score(
        intent.work_mode,
        posting.work_mode,
        f"{posting.title} {posting.description} {posting.location}",
    )

    employment_score = _employment_score(
        intent.employment_type,
        posting.employment_type,
    )

    dimensions = {
        "title": title_score,
        "location": location_score,
        "seniority": seniority_score,
        "work_mode": work_mode_score,
        "employment_type": employment_score,
    }

    score = sum(
        dimensions[name] * WEIGHTS[name]
        for name in WEIGHTS
    )

    reasons = [
        f"{name}={value:.2f} (weight={WEIGHTS[name]:.2f})"
        for name, value in dimensions.items()
    ]

    return round(max(0.0, min(score, 1.0)), 4), reasons


def score_and_filter_postings(
    postings: Iterable[JobPosting],
    intent: ParsedIntent,
    threshold: float = MIN_RELEVANCE_SCORE,
) -> list[JobPosting]:
    """Score postings, retain those meeting the relevance threshold."""

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")

    accepted: list[JobPosting] = []

    for posting in postings:
        score, reasons = score_posting(posting, intent)

        if score < threshold:
            continue

        accepted.append(
            posting.model_copy(
                update={
                    "relevance_score": score,
                    "relevance_reasons": reasons,
                }
            )
        )

    return accepted
