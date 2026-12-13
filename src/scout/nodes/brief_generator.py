
"""Generate a structured, evidence-backed MarketBrief."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from pydantic import ValidationError

from scout.config import get_llm
from scout.state import (
    CompensationStats,
    EmployerDemand,
    EvidenceReference,
    MarketBrief,
    MarketInsight,
    PercentileBand,
    Recommendations,
    RunNotes,
    SkillDemand,
)
from scout.utils.provenance import (
    ProvenanceError,
    assert_valid_provenance,
)


# ============================================================
# Generic helpers
# ============================================================

def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, Mapping):
        return dict(value)
    return value


def _first(data: Any, *keys: str, default: Any = None) -> Any:
    data = _plain(data)

    if isinstance(data, Mapping):
        for key in keys:
            if key in data and data[key] is not None:
                return data[key]

    for key in keys:
        if hasattr(data, key):
            value = getattr(data, key)
            if value is not None:
                return value

    return default


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    return [value]


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if result >= 0 and result < float("inf") else default
    except (TypeError, ValueError, OverflowError):
        return default


def _posting_id(posting: Any) -> str:
    return str(_first(posting, "id", default="")).strip()


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None

    if isinstance(value, datetime):
        result = value
    else:
        try:
            result = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )
        except (TypeError, ValueError):
            return None

    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)

    return result.astimezone(timezone.utc)


def _unique_ids(values: Any, valid_ids: set[str]) -> list[str]:
    result = []
    seen = set()

    for value in _as_list(values):
        posting_id = str(value).strip()
        if posting_id in valid_ids and posting_id not in seen:
            result.append(posting_id)
            seen.add(posting_id)

    return result


# ============================================================
# Compact, safe context for the LLM
# ============================================================

def _build_generation_context(state: dict) -> dict:
    postings = state.get("deduped_postings", [])

    posting_catalog = []
    for posting in postings:
        posting_catalog.append(
            {
                "id": _posting_id(posting),
                "title": _first(posting, "title"),
                "company": _first(posting, "company"),
                "location": _first(posting, "location"),
                "url": str(_first(posting, "url", default="")),
                "source": _first(posting, "source", default="adzuna"),
                "observed_at": str(
                    _first(posting, "observed_at", default="")
                ),
                "relevance_score": _first(posting, "relevance_score"),
            }
        )

    return {
        "request": state.get("raw_request", ""),
        "parsed_intent": _plain(state.get("parsed_intent")),
        "aggregated_facts": _plain(state.get("aggregated_facts") or {}),
        "posting_evidence_catalog": posting_catalog,
        "search_exhausted": state.get("search_exhausted", False),
        "assumptions": state.get("assumptions", []),
    }


def _build_prompt(context: dict) -> str:
    return f"""
You are generating an evidence-backed talent market brief.

Return a valid MarketBrief matching the supplied structured output schema.

STRICT RULES:
1. Use only the supplied aggregated facts and posting evidence catalog.
2. Never invent employers, skills, salary figures, market statistics, or evidence.
3. Every EvidenceReference must exactly match a posting in the catalog:
   posting_id, url, source, and observed_at.
4. Every supporting_posting_ids value must contain only IDs from the catalog.
5. Do not cite a posting more than once inside one insight.
6. Distinguish advertised salary ranges from actual accepted compensation.
7. If salary data is unavailable, leave salary distributions and midpoint null.
8. Do not turn assumptions into verified facts.
9. Use the target currency specified in parsed_intent.
10. Keep claims proportional to the amount of evidence.
11. Do not invent evidence to make the report look complete.
12. Recommendations must be traceable to the observed skills and role.

For zero postings, return a valid empty-market brief with:
- total_postings = 0
- recent_postings_7d = 0
- empty top_employers, top_skills and insights
- zero compensation disclosure
- a cautious hiring outlook and explicit limitations.

INPUT DATA:
{json.dumps(context, ensure_ascii=False, default=str)}
""".strip()


# ============================================================
# Deterministic fallback helpers
# ============================================================

def _build_compensation(
    state: dict,
    total_postings: int,
    valid_ids: set[str],
) -> CompensationStats:
    facts = state.get("aggregated_facts") or {}
    raw = _first(facts, "compensation", default={}) or {}

    intent = state.get("parsed_intent")
    currency = str(
        _first(intent, "target_currency", default="USD")
    ).upper()

    disclosed = min(
        _safe_int(_first(raw, "disclosed_count")),
        total_postings,
    )
    excluded = _safe_int(_first(raw, "excluded_count"))
    contractors = _safe_int(
        _first(raw, "contractor_postings_separated")
    )

    disclosure_pct = (
        round(disclosed / total_postings * 100, 1)
        if total_postings
        else 0.0
    )

    def parse_band(*keys: str) -> PercentileBand | None:
        raw_band = _first(raw, *keys)
        if not raw_band:
            return None

        try:
            return PercentileBand.model_validate(raw_band)
        except (ValidationError, TypeError, ValueError):
            return None

    min_band = parse_band(
        "min_salary_distribution",
        "minimum_salary_distribution",
    )
    max_band = parse_band(
        "max_salary_distribution",
        "maximum_salary_distribution",
    )

    midpoint = _first(raw, "midpoint_median")
    try:
        midpoint = float(midpoint) if midpoint is not None else None
        if midpoint is not None and midpoint <= 0:
            midpoint = None
    except (TypeError, ValueError):
        midpoint = None

    supporting_ids = _unique_ids(
        _first(raw, "supporting_posting_ids", default=[]),
        valid_ids,
    )

    return CompensationStats(
        currency=currency,
        period="annual",
        methodology_note=_first(
            raw,
            "methodology_note",
            default=(
                "Advertised annual full-time salary ranges are analyzed "
                "separately from contractor and part-time compensation. "
                "These figures represent posted pay bands, not accepted offers."
            ),
        ),
        annual_hours_assumption=_safe_int(
            _first(raw, "annual_hours_assumption", default=2080),
            2080,
        ) or 2080,
        fx_sources=_as_list(_first(raw, "fx_sources", default=[])),
        fx_conversion_date_range=str(
            _first(
                raw,
                "fx_conversion_date_range",
                default="N/A (single currency)",
            )
        ),
        min_salary_distribution=min_band,
        max_salary_distribution=max_band,
        midpoint_median=midpoint,
        disclosed_count=disclosed,
        excluded_count=excluded,
        contractor_postings_separated=min(contractors, total_postings),
        total_postings=total_postings,
        disclosure_pct=disclosure_pct,
        supporting_posting_ids=supporting_ids,
    )


def _build_employers(
    postings: list,
    valid_ids: set[str],
    aggregated_facts: dict,
) -> list[EmployerDemand]:
    # Prefer the deterministic employer counts computed in Phase 3.
    raw_employers = _first(
        aggregated_facts,
        "top_employers",
        "employers",
        default=[],
    )

    if raw_employers:
        results = []

        for item in _as_list(raw_employers):
            name = _first(item, "employer", "company", "name")
            count = _safe_int(
                _first(item, "posting_count", "count")
            )
            ids = _unique_ids(
                _first(item, "supporting_posting_ids", default=[]),
                valid_ids,
            )

            if name and count > 0 and ids:
                results.append(
                    EmployerDemand(
                        employer=str(name),
                        posting_count=min(count, len(ids)),
                        supporting_posting_ids=ids,
                    )
                )

        if results:
            return results[:10]

    grouped: dict[str, list[str]] = defaultdict(list)
    display_names: dict[str, str] = {}

    for posting in postings:
        posting_id = _posting_id(posting)
        company = str(_first(posting, "company", default="Unknown")).strip()

        if not posting_id or not company:
            continue

        key = company.casefold()
        display_names.setdefault(key, company)
        grouped[key].append(posting_id)

    results = []
    for key, ids in sorted(
        grouped.items(),
        key=lambda item: (-len(item[1]), display_names[item[0]].casefold()),
    )[:10]:
        results.append(
            EmployerDemand(
                employer=display_names[key],
                posting_count=len(ids),
                supporting_posting_ids=ids,
            )
        )

    return results


def _build_skills(
    state: dict,
    total_postings: int,
    valid_ids: set[str],
) -> list[SkillDemand]:
    skill_posting_ids: dict[str, set[str]] = defaultdict(set)

    for batch in state.get("batch_results", []):
        extracted = _first(batch, "extracted_skills", default={}) or {}

        for posting_id, skills in extracted.items():
            posting_id = str(posting_id)

            if posting_id not in valid_ids:
                continue

            for skill in _as_list(skills):
                name = str(skill).strip()
                if name:
                    skill_posting_ids[name].add(posting_id)

    results = []

    for skill, ids in sorted(
        skill_posting_ids.items(),
        key=lambda item: (-len(item[1]), item[0].casefold()),
    )[:15]:
        count = len(ids)

        results.append(
            SkillDemand(
                skill=skill,
                posting_count=count,
                frequency_pct=round(
                    count / total_postings * 100, 1
                ) if total_postings else 0.0,
                supporting_posting_ids=sorted(ids),
            )
        )

    return results


def _build_evidence(postings: list, limit: int = 5) -> list[EvidenceReference]:
    references = []

    for posting in postings[:limit]:
        try:
            references.append(
                EvidenceReference(
                    posting_id=_posting_id(posting),
                    url=_first(posting, "url"),
                    source=_first(posting, "source", default="adzuna"),
                    observed_at=_first(posting, "observed_at"),
                )
            )
        except (ValidationError, TypeError, ValueError):
            continue

    return references


def _build_insights(
    postings: list,
    total_postings: int,
) -> list[MarketInsight]:
    if total_postings == 0:
        return []

    evidence = _build_evidence(postings)

    if not evidence:
        return []

    confidence = "Low"
    if total_postings >= 30:
        confidence = "High"
    elif total_postings >= 15:
        confidence = "Medium"

    return [
        MarketInsight(
            claim=(
                f"The search identified {total_postings} unique relevant "
                "job postings in the collected market sample."
            ),
            confidence=confidence,
            supporting_posting_count=len(evidence),
            evidence=evidence,
            caveat=(
                "This is a collected job-posting sample, not a complete "
                "census of hiring demand."
            ),
        )
    ]


def _build_run_notes(state: dict, total_postings: int) -> RunNotes:
    qa = state.get("clarification_qa", []) or []

    questions = []
    answers = []

    for item in qa:
        question = _first(item, "question")
        answer = _first(item, "answer")

        if question:
            questions.append(str(question))
        if answer:
            answers.append(str(answer))

    assumptions = [
        str(item)
        for item in state.get("assumptions", [])
        if item
    ]

    facts = state.get("aggregated_facts") or {}
    limitations = [
        str(item)
        for item in _as_list(
            _first(facts, "limitations", default=[])
        )
        if item
    ]

    if not total_postings:
        limitations.append(
            "No relevant postings were available to support market estimates."
        )

    if state.get("search_exhausted"):
        limitations.append(
            "The configured search broadening attempts were exhausted."
        )

    return RunNotes(
        questions_asked=questions,
        answers_received=answers,
        assumptions=list(dict.fromkeys(assumptions)),
        search_attempts=_safe_int(
            state.get("broadening_attempt", 0)
        ) + (1 if state.get("search_plan") else 0),
        search_exhausted=bool(state.get("search_exhausted", False)),
        http_requests_used=_safe_int(state.get("http_requests_used", 0)),
        api_postings_fetched=len(state.get("raw_postings", [])),
        unique_postings_analyzed=total_postings,
        limitations=list(dict.fromkeys(limitations)),
    )


def _build_fallback_brief(state: dict) -> MarketBrief:
    """Build a valid brief without an LLM call."""
    postings = state.get("deduped_postings", [])
    facts = state.get("aggregated_facts") or {}
    intent = state.get("parsed_intent")

    total = len(postings)
    valid_ids = {
        _posting_id(posting)
        for posting in postings
        if _posting_id(posting)
    }

    role = str(_first(intent, "role", default="Target role"))
    location = str(_first(intent, "location", default="Target location"))

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=7)

    recent_count = 0
    for posting in postings:
        created_at = _parse_datetime(
            _first(posting, "created_at")
        )
        if created_at and created_at >= cutoff:
            recent_count += 1

    top_employers = _build_employers(
        postings,
        valid_ids,
        facts,
    )

    top_skills = _build_skills(
        state,
        total,
        valid_ids,
    )

    compensation = _build_compensation(
        state,
        total,
        valid_ids,
    )

    insights = _build_insights(
        postings,
        total,
    )

    if total >= 30:
        outlook = "Favourable"
        outlook_reason = (
            "The collected sample contains a relatively substantial "
            "number of relevant postings. This is a directional signal, "
            "not a guarantee of hiring outcomes."
        )
    elif total >= 10:
        outlook = "Competitive"
        outlook_reason = (
            "The collected sample indicates some hiring activity, "
            "but the available evidence is insufficient to establish "
            "a strong market-wide outlook."
        )
    else:
        outlook = "Hard to fill"
        outlook_reason = (
            "The collected sample is small. This may indicate limited "
            "observed demand or search coverage limitations; it does "
            "not establish that the role is universally hard to fill."
        )

    recommended_skills = [
        item.skill for item in top_skills[:5]
    ]

    if total:
        summary = (
            f"The search identified {total} unique relevant postings "
            f"for {role} in {location}. "
            f"{len(top_employers)} employers and "
            f"{len(top_skills)} distinct skills were identified "
            "in the analyzed sample."
        )
    else:
        summary = (
            f"No relevant postings were found for {role} in {location} "
            "after the configured search process. Market statistics "
            "cannot be reliably estimated from an empty sample."
        )

    recommendations = Recommendations(
        suggested_job_title=role,
        suggested_salary_band=None,
        recommended_skills=recommended_skills,
        rationale=(
            "Recommendations are based on the skills observed in the "
            "analyzed postings. "
            if recommended_skills
            else "No skill recommendations can be supported because "
                 "no posting-level skill evidence was available."
        ),
    )

    return MarketBrief(
        role=role,
        location=location,
        summary=summary,
        total_postings=total,
        recent_postings_7d=min(recent_count, total),
        top_employers=top_employers,
        compensation=compensation,
        top_skills=top_skills,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        hiring_outlook_reason=outlook_reason,
        run_notes=_build_run_notes(state, total),
    )


# ============================================================
# Main LangGraph node
# ============================================================

def generate_brief_node(state: dict) -> dict:
    """Generate, validate and return the final MarketBrief.

    If structured LLM generation or provenance validation fails,
    a deterministic brief is generated from the collected evidence.
    """
    postings = state.get("deduped_postings", [])

    # The deterministic fallback is always available.
    fallback_brief = _build_fallback_brief(state)

    try:
        context = _build_generation_context(state)
        prompt = _build_prompt(context)

        structured_llm = (
            get_llm()
            .with_structured_output(MarketBrief)
            .with_retry(stop_after_attempt=2)
        )

        generated = structured_llm.invoke(prompt)

        # Enforce the expected schema even if a provider returns a dict.
        if isinstance(generated, MarketBrief):
            brief = generated
        else:
            brief = MarketBrief.model_validate(generated)

        # The generated brief must be traceable to real collected postings.
        assert_valid_provenance(
            brief=brief,
            deduped_postings=postings,
        )

        return {
            "market_brief": brief,
            "assumptions": [
                "Final brief generated using structured LLM output.",
                "Evidence provenance validation passed.",
            ],
        }

    except (ProvenanceError, ValidationError, ValueError, TypeError) as exc:
        # Invalid structured output or fabricated/mismatched evidence.
        reason = f"Structured brief rejected: {type(exc).__name__}: {exc}"

    except Exception as exc:
        # Includes provider errors, missing API keys and exhausted retries.
        reason = f"LLM brief generation failed: {type(exc).__name__}: {exc}"

    # Deterministic fallback must pass the same provenance audit.
    assert_valid_provenance(
        brief=fallback_brief,
        deduped_postings=postings,
    )

    return {
        "market_brief": fallback_brief,
        "assumptions": [
            reason,
            "A deterministic template brief was generated instead.",
            "Fallback brief provenance validation passed.",
        ],
    }
