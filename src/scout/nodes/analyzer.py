
"""Parallel job-posting analysis using LangGraph Send."""

import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from scout.config import BATCH_SIZE, get_llm
from scout.state import (
    BatchAnalysis,
    BatchInput,
    BatchLLMResponse,
    ScoutState,
)
from scout.utils.skills import canonicalize_posting_skills


logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 40


def _normalize_company(company: str) -> str:
    """Normalize employer names for deterministic counting."""
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^a-z0-9]+", " ", company.casefold()),
    ).strip()


def fan_out_batches(state: ScoutState) -> list[Send]:
    """
    Split deduplicated postings into disjoint batches and dispatch
    each batch to analyze_batch_node.

    Every posting is assigned to exactly one batch.
    """

    postings = state.get("deduped_postings", [])

    if not postings:
        return []

    batch_size = min(BATCH_SIZE, MAX_BATCH_SIZE)

    if batch_size < 1:
        raise ValueError("BATCH_SIZE must be positive")

    sends: list[Send] = []

    for index, start in enumerate(range(0, len(postings), batch_size)):
        batch_postings = postings[start : start + batch_size]

        batch = BatchInput(
            batch_id=f"batch_{index + 1:03d}",
            postings=batch_postings,
        )

        sends.append(
            Send(
                "analyze_batch_node",
                {"batch_input": batch},
            )
        )

    return sends


def _build_batch_prompt(batch: BatchInput) -> list:
    """Build a bounded prompt containing only the batch's job evidence."""

    posting_lines = []

    for posting in batch.postings:
        posting_lines.append(
            f"""
Posting ID: {posting.id}
Title: {posting.title}
Description:
{posting.description[:6000]}
""".strip()
        )

    human_content = (
        f"Extract skills from the following {len(batch.postings)} job postings.\n"
        "Return exactly one item for each supplied posting ID.\n"
        "Only include skills explicitly requested, required, or clearly "
        "listed as preferred qualifications in the posting.\n"
        "Do not infer skills from the job title alone.\n"
        "Do not invent posting IDs or skills.\n\n"
        + "\n\n---\n\n".join(posting_lines)
    )

    return [
        SystemMessage(
            content=(
                "You are a conservative job-description skill extractor. "
                "Extract technical, engineering, tooling, platform, "
                "programming-language, framework, and relevant domain skills. "
                "Avoid generic soft skills and unsupported assumptions."
            )
        ),
        HumanMessage(content=human_content),
    ]


def _empty_batch_result(
    batch: BatchInput,
    error: str,
) -> BatchAnalysis:
    """Return a valid batch result when structured extraction fails."""

    company_counts: dict[str, int] = {}
    company_ids: dict[str, list[str]] = {}

    for posting in batch.postings:
        company = _normalize_company(posting.company)
        if not company:
            continue

        company_counts[company] = company_counts.get(company, 0) + 1
        company_ids.setdefault(company, []).append(posting.id)

    return BatchAnalysis(
        batch_id=batch.batch_id,
        analyzed_posting_ids=[p.id for p in batch.postings],
        extracted_skills={p.id: [] for p in batch.postings},
        employer_counts=company_counts,
        employer_posting_ids=company_ids,
        analysis_errors=[error],
    )


def analyze_batch_node(state: dict[str, Any]) -> dict:
    """
    Analyze one batch.

    The Send payload contains `batch_input`; this worker does not
    require the complete parent ScoutState.
    """

    batch_data = state.get("batch_input")

    if batch_data is None:
        raise ValueError("batch_input is required by analyze_batch_node")

    batch = (
        batch_data
        if isinstance(batch_data, BatchInput)
        else BatchInput.model_validate(batch_data)
    )

    if not batch.postings:
        return {
            "batch_results": [
                BatchAnalysis(
                    batch_id=batch.batch_id,
                    analyzed_posting_ids=[],
                    extracted_skills={},
                    employer_counts={},
                    employer_posting_ids={},
                    analysis_errors=[],
                )
            ]
        }

    if len(batch.postings) > MAX_BATCH_SIZE:
        raise ValueError(
            f"Batch {batch.batch_id} exceeds maximum size "
            f"of {MAX_BATCH_SIZE}"
        )

    posting_ids = [p.id for p in batch.postings]

    if len(posting_ids) != len(set(posting_ids)):
        raise ValueError(
            f"Batch {batch.batch_id} contains duplicate posting IDs"
        )

    company_counts: dict[str, int] = {}
    company_ids: dict[str, list[str]] = {}

    for posting in batch.postings:
        company = _normalize_company(posting.company)
        if not company:
            continue

        company_counts[company] = company_counts.get(company, 0) + 1
        company_ids.setdefault(company, []).append(posting.id)

    try:
        structured_llm = (
            get_llm()
            .with_structured_output(BatchLLMResponse)
            .with_retry(stop_after_attempt=2)
        )

        response = structured_llm.invoke(
            _build_batch_prompt(batch)
        )

        if not isinstance(response, BatchLLMResponse):
            response = BatchLLMResponse.model_validate(response)

        allowed_ids = set(posting_ids)
        extracted: dict[str, list[str]] = {
            posting_id: [] for posting_id in posting_ids
        }

        for item in response.items:
            if item.posting_id not in allowed_ids:
                logger.warning(
                    "Ignoring unknown posting ID %s in batch %s",
                    item.posting_id,
                    batch.batch_id,
                )
                continue

            extracted[item.posting_id].extend(item.raw_skills)

        # Canonicalize and deduplicate separately for each posting.
        extracted = canonicalize_posting_skills(extracted)

        result = BatchAnalysis(
            batch_id=batch.batch_id,
            analyzed_posting_ids=posting_ids,
            extracted_skills=extracted,
            employer_counts=company_counts,
            employer_posting_ids=company_ids,
            analysis_errors=[],
        )

    except Exception as exc:
        logger.exception(
            "Skill extraction failed for batch %s",
            batch.batch_id,
        )

        result = _empty_batch_result(
            batch,
            f"Skill extraction failed: {type(exc).__name__}",
        )

    # batch_results is an operator.add reducer in ScoutState.
    return {"batch_results": [result]}
