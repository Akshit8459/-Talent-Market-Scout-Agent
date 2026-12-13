
"""Parse, normalize, relevance-filter and deduplicate job postings."""

import logging
import re
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from scout.state import JobPosting, ParsedIntent, ScoutState
from scout.utils.dedupe import dedupe_postings
from scout.utils.relevance import score_and_filter_postings
from scout.utils.salary import normalize_salary


logger = logging.getLogger(__name__)


COUNTRY_CURRENCY = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "uk": "GBP",
    "de": "EUR",
    "fr": "EUR",
    "es": "EUR",
    "it": "EUR",
    "nl": "EUR",
    "ca": "CAD",
    "au": "AUD",
    "ch": "CHF",
    "sg": "SGD",
}


EMPLOYMENT_ALIASES = {
    "full_time": "full_time",
    "full-time": "full_time",
    "permanent": "full_time",
    "contract": "contract",
    "contractor": "contract",
    "temporary": "contract",
    "part_time": "part_time",
    "part-time": "part_time",
}


WORK_MODE_TERMS = {
    "remote": ("remote", "work from home", "wfh"),
    "hybrid": ("hybrid",),
    "onsite": ("on-site", "onsite", "office-based"),
}


def _clean_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, dict):
        value = value.get("display_name", "")

    return re.sub(r"\s+", " ", str(value)).strip()


def _parse_datetime(value: Any) -> datetime | None:
    if not value:
        return None

    try:
        if isinstance(value, datetime):
            parsed = value
        else:
            parsed = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    except (TypeError, ValueError):
        return None


def _infer_employment_type(raw: dict) -> str:
    candidates = [
        raw.get("employment_type"),
        raw.get("contract_time"),
        raw.get("contract_type"),
    ]

    for candidate in candidates:
        value = _clean_text(candidate).casefold()

        if value in EMPLOYMENT_ALIASES:
            return EMPLOYMENT_ALIASES[value]

    return "unknown"


def _infer_work_mode(raw: dict) -> str:
    explicit = _clean_text(raw.get("work_mode")).casefold()

    if explicit in {"remote", "hybrid", "onsite"}:
        return explicit

    text = " ".join([
        _clean_text(raw.get("title")),
        _clean_text(raw.get("description")),
        _clean_text(raw.get("location")),
    ]).casefold()

    for mode, terms in WORK_MODE_TERMS.items():
        if any(term in text for term in terms):
            return mode

    return "unknown"


def _infer_salary_period(raw: dict) -> str:
    """
    Use explicit period metadata when available.

    Adzuna salary_min/max are generally annualized in its salary
    search results. Default to annual only for that known format.
    """
    period = _clean_text(
        raw.get("salary_period") or raw.get("period")
    ).casefold()

    aliases = {
        "year": "annual",
        "yearly": "annual",
        "annual": "annual",
        "annually": "annual",
        "month": "monthly",
        "monthly": "monthly",
        "week": "weekly",
        "weekly": "weekly",
        "day": "daily",
        "daily": "daily",
        "hour": "hourly",
        "hourly": "hourly",
    }

    if period:
        return aliases.get(period, "annual")

    return "annual"


def _infer_currency(raw: dict, state: ScoutState) -> str:
    explicit = _clean_text(raw.get("salary_currency")).upper()

    if explicit:
        return explicit

    plan = state.get("search_plan")
    if plan:
        return COUNTRY_CURRENCY.get(
            plan.country_code.casefold(),
            state["parsed_intent"].target_currency,
        )

    intent = state.get("parsed_intent")
    return intent.target_currency if intent else "USD"


def _build_posting(
    raw: dict,
    intent: ParsedIntent,
    state: ScoutState,
) -> JobPosting:
    """Convert one raw source record into the project schema."""

    posting_id = _clean_text(raw.get("id"))
    title = _clean_text(raw.get("title"))

    company = _clean_text(raw.get("company"))
    if isinstance(raw.get("company"), dict):
        company = _clean_text(raw["company"].get("display_name"))

    location = _clean_text(raw.get("location"))

    description = _clean_text(raw.get("description"))

    url = (
        raw.get("redirect_url")
        or raw.get("url")
        or raw.get("apply_url")
    )

    if not all([posting_id, title, company, location, url]):
        raise ValueError("Missing required posting fields")

    created_at = _parse_datetime(
        raw.get("created_at") or raw.get("created")
    )

    observed_at = datetime.now(timezone.utc)

    employment_type = _infer_employment_type(raw)
    work_mode = _infer_work_mode(raw)

    normalization = None
    salary_excluded_reason = None

    salary_min = raw.get("salary_min")
    salary_max = raw.get("salary_max")

    if salary_min is not None or salary_max is not None:
        result = normalize_salary(
            posting_id=posting_id,
            minimum=salary_min,
            maximum=salary_max,
            currency=_infer_currency(raw, state),
            period=_infer_salary_period(raw),
            target_currency=intent.target_currency,
            employment_type=employment_type,
        )

        normalization = result.normalization
        salary_excluded_reason = result.excluded_reason

    return JobPosting(
        id=posting_id,
        title=title,
        company=company,
        location=location,
        created_at=created_at,
        employment_type=employment_type,
        work_mode=work_mode,
        description=description,
        url=url,
        source=_clean_text(raw.get("source")) or "adzuna",
        observed_at=observed_at,
        relevance_score=0.0,
        relevance_reasons=[],
        salary_normalization=normalization,
        salary_excluded_reason=salary_excluded_reason,
        audit_metadata={
            "salary_is_predicted": str(
                raw.get("salary_is_predicted", False)
            ),
        },
    )


def normalize_filter_dedupe_node(
    state: ScoutState,
) -> dict:
    """
    Normalize raw records, apply deterministic relevance filtering,
    then deduplicate the accepted postings.
    """

    intent = state.get("parsed_intent")

    if intent is None:
        raise ValueError(
            "parsed_intent is required before normalization."
        )

    raw_postings = state.get("raw_postings", [])

    parsed: list[JobPosting] = []
    assumptions: list[str] = []
    parse_errors = 0

    for raw in raw_postings:
        try:
            if not isinstance(raw, dict):
                raise ValueError("Raw posting must be a dictionary")

            posting = _build_posting(raw, intent, state)
            parsed.append(posting)

        except (ValueError, ValidationError, TypeError) as exc:
            parse_errors += 1
            logger.warning("Skipping invalid job posting: %s", exc)

    if not raw_postings:
        assumptions.append("The search returned no raw job postings.")

    if parse_errors:
        assumptions.append(
            f"{parse_errors} raw postings were rejected during parsing."
        )

    relevant = score_and_filter_postings(
        parsed,
        intent,
    )

    filtered_count = len(parsed) - len(relevant)

    if filtered_count:
        assumptions.append(
            f"{filtered_count} postings were excluded by relevance scoring."
        )

    unique_postings = dedupe_postings(relevant)

    duplicate_count = len(relevant) - len(unique_postings)

    if duplicate_count:
        assumptions.append(
            f"{duplicate_count} duplicate postings were removed."
        )

    return {
        "deduped_postings": unique_postings,
        "assumptions": assumptions,
    }
