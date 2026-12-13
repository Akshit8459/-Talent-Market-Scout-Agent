
"""Deterministic aggregation of parallel job-posting analyses."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from scout.state import (
    EvidenceReference,
    ScoutState,
)
from scout.utils.salary import salary_distributions
from scout.utils.skills import canonicalize_skills


def _confidence(
    supporting_count: int,
    total_postings: int,
) -> str:
    """
    Assign confidence using sample size and evidence coverage.

    These are project-defined heuristic thresholds, not statistical
    confidence intervals.
    """

    if total_postings <= 0 or supporting_count <= 0:
        return "Low"

    coverage = supporting_count / total_postings

    if supporting_count >= 20 and coverage >= 0.50:
        return "High"

    if supporting_count >= 8 and coverage >= 0.20:
        return "Medium"

    return "Low"


def _percentile_to_dict(value: Any) -> dict | None:
    if value is None:
        return None

    return value.model_dump()


def aggregate_evidence_node(state: ScoutState) -> dict:
    """
    Merge batch results and calculate market metrics deterministically.

    LLM-generated batch extraction is used only for skill extraction.
    Employer counts, skill frequencies, compensation and recency
    are recomputed from the validated evidence.
    """

    postings = state.get("deduped_postings", [])
    batch_results = state.get("batch_results", [])
    intent = state.get("parsed_intent")

    total_postings = len(postings)
    posting_by_id = {posting.id: posting for posting in postings}

    if len(posting_by_id) != total_postings:
        raise ValueError(
            "deduped_postings contains duplicate IDs before aggregation"
        )

    expected_ids = set(posting_by_id)
    analyzed_ids: list[str] = []
    posting_skills: dict[str, list[str]] = {}

    batch_ids: set[str] = set()
    batch_errors: list[str] = []

    for batch in batch_results:
        if batch.batch_id in batch_ids:
            raise ValueError(
                f"Duplicate batch result: {batch.batch_id}"
            )

        batch_ids.add(batch.batch_id)

        for posting_id in batch.analyzed_posting_ids:
            if posting_id not in expected_ids:
                raise ValueError(
                    f"Batch {batch.batch_id} contains unknown posting "
                    f"ID: {posting_id}"
                )

            analyzed_ids.append(posting_id)

        for posting_id, skills in batch.extracted_skills.items():
            if posting_id not in expected_ids:
                raise ValueError(
                    f"Batch {batch.batch_id} extracted skills for "
                    f"unknown posting ID: {posting_id}"
                )

            posting_skills.setdefault(posting_id, []).extend(skills)

        batch_errors.extend(batch.analysis_errors)

    analyzed_counter = Counter(analyzed_ids)

    duplicates = [
        posting_id
        for posting_id, count in analyzed_counter.items()
        if count > 1
    ]

    if duplicates:
        raise ValueError(
            "Map-Reduce integrity failure: postings analyzed more than "
            f"once: {duplicates[:10]}"
        )

    missing_ids = expected_ids - set(analyzed_ids)

    if missing_ids:
        raise ValueError(
            "Map-Reduce integrity failure: postings not analyzed: "
            f"{sorted(missing_ids)[:10]}"
        )

    # ---------------------------------------
    # 1. Deterministic employer demand
    # ---------------------------------------

    employer_ids: dict[str, list[str]] = defaultdict(list)
    employer_names: dict[str, str] = {}

    for posting in postings:
        employer_key = " ".join(posting.company.casefold().split())

        if not employer_key:
            continue

        employer_ids[employer_key].append(posting.id)
        employer_names.setdefault(employer_key, posting.company.strip())

    sorted_employers = sorted(
        employer_ids.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )

    top_employers = [
        {
            "employer": employer_names[key],
            "posting_count": len(ids),
            "supporting_posting_ids": sorted(ids),
        }
        for key, ids in sorted_employers[:10]
    ]

    # ---------------------------------------
    # 2. Deterministic skill demand
    # ---------------------------------------

    canonical_by_posting = {
        posting_id: canonicalize_skills(skills)
        for posting_id, skills in posting_skills.items()
    }

    skill_posting_ids: dict[str, list[str]] = defaultdict(list)

    for posting_id, skills in canonical_by_posting.items():
        # A set ensures one contribution per skill per posting.
        for skill in set(skills):
            skill_posting_ids[skill].append(posting_id)

    sorted_skills = sorted(
        skill_posting_ids.items(),
        key=lambda item: (-len(item[1]), item[0].casefold()),
    )

    top_skills = [
        {
            "skill": skill,
            "posting_count": len(ids),
            "frequency_pct": round(
                (len(ids) / total_postings) * 100, 1
            ) if total_postings else 0.0,
            "supporting_posting_ids": sorted(ids),
            "confidence": _confidence(len(ids), total_postings),
        }
        for skill, ids in sorted_skills[:20]
    ]

    # ---------------------------------------
    # 3. Salary distributions
    # ---------------------------------------

    salary_stats = salary_distributions(postings)

    full_time_postings = [
        posting
        for posting in postings
        if posting.employment_type == "full_time"
    ]

    salary_disclosed = [
        posting
        for posting in full_time_postings
        if posting.salary_normalization is not None
    ]

    salary_excluded_count = (
        len(full_time_postings) - len(salary_disclosed)
    )

    contractor_count = sum(
        posting.employment_type == "contract"
        for posting in postings
    )

    salary_supporting_ids = [
        posting.id for posting in salary_disclosed
    ]

    fx_sources = sorted({
        posting.salary_normalization.fx_source
        for posting in salary_disclosed
        if posting.salary_normalization is not None
    })

    fx_dates = sorted({
        posting.salary_normalization.fx_date
        for posting in salary_disclosed
        if posting.salary_normalization is not None
    })

    fx_date_range = (
        f"{fx_dates[0]} to {fx_dates[-1]}"
        if fx_dates else "N/A"
    )

    target_currency = (
        intent.target_currency if intent else "USD"
    )

    disclosure_pct = (
        round(
            len(salary_disclosed) / total_postings * 100,
            1,
        )
        if total_postings else 0.0
    )

    compensation = {
        "currency": target_currency,
        "period": "annual",
        "methodology_note": (
            "P25/P50/P75 are calculated separately over annual "
            "advertised salary minimums and maximums. Midpoint median "
            "is supplemental. Only normalized full-time postings are "
            "included; contractor compensation is reported separately. "
            "Disclosure percentage uses all unique relevant postings "
            "as its denominator."
        ),
        "annual_hours_assumption": 2080,
        "fx_sources": fx_sources,
        "fx_conversion_date_range": fx_date_range,
        "min_salary_distribution": _percentile_to_dict(
            salary_stats["min_salary_distribution"]
        ),
        "max_salary_distribution": _percentile_to_dict(
            salary_stats["max_salary_distribution"]
        ),
        "midpoint_median": salary_stats["midpoint_median"],
        "disclosed_count": len(salary_disclosed),
        "excluded_count": salary_excluded_count,
        "contractor_postings_separated": contractor_count,
        "total_postings": total_postings,
        "disclosure_pct": disclosure_pct,
        "supporting_posting_ids": sorted(salary_supporting_ids),
    }

    # ---------------------------------------
    # 4. Recent posting count
    # ---------------------------------------

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=7)

    recent_count = sum(
        1
        for posting in postings
        if posting.created_at is not None
        and posting.created_at >= cutoff
        and posting.created_at <= now
    )

    # ---------------------------------------
    # 5. Evidence-backed skill insights
    # ---------------------------------------

    insights = []

    for skill, ids in sorted_skills[:5]:
        evidence = []

        for posting_id in sorted(ids):
            posting = posting_by_id[posting_id]

            evidence.append(
                EvidenceReference(
                    posting_id=posting.id,
                    url=posting.url,
                    source=posting.source,
                    observed_at=posting.observed_at,
                )
            )

        insights.append({
            "claim": (
                f"{skill} is explicitly requested in "
                f"{len(ids)} of {total_postings} relevant postings."
            ),
            "confidence": _confidence(len(ids), total_postings),
            "supporting_posting_count": len(ids),
            "evidence": [
                item.model_dump(mode="json")
                for item in evidence
            ],
            "caveat": (
                "Skill demand reflects extracted job-description "
                "requirements, not independently verified hiring demand."
            ),
        })

    # ---------------------------------------
    # 6. Analysis quality and final facts
    # ---------------------------------------

    extraction_failed_batches = sum(
        bool(batch.analysis_errors)
        for batch in batch_results
    )

    if total_postings == 0:
        overall_confidence = "Low"
    elif (
        extraction_failed_batches == 0
        and total_postings >= 20
        and len(analyzed_ids) == total_postings
    ):
        overall_confidence = "High"
    elif (
        total_postings >= 8
        and len(analyzed_ids) == total_postings
    ):
        overall_confidence = "Medium"
    else:
        overall_confidence = "Low"

    limitations = list(batch_errors)

    if total_postings < 15:
        limitations.append(
            f"Sparse sample: only {total_postings} unique relevant "
            "postings were available."
        )

    if extraction_failed_batches:
        limitations.append(
            f"Skill extraction failed in {extraction_failed_batches} "
            "batch(es). Employer and compensation metrics were still "
            "calculated from the normalized postings."
        )

    if not salary_disclosed:
        limitations.append(
            "No normalized full-time salary ranges were available."
        )

    aggregated_facts = {
        "total_postings": total_postings,
        "recent_postings_7d": recent_count,
        "top_employers": top_employers,
        "compensation": compensation,
        "top_skills": top_skills,
        "insights": insights,
        "overall_confidence": overall_confidence,
        "evidence_status": (
            "empty" if total_postings == 0
            else "sparse" if total_postings < 15
            else "sufficient"
        ),
        "analyzed_posting_count": len(analyzed_ids),
        "batch_count": len(batch_results),
        "analysis_errors": batch_errors,
        "limitations": limitations,
        "supporting_posting_ids": sorted(expected_ids),
    }

    return {
        "aggregated_facts": aggregated_facts,
    }
