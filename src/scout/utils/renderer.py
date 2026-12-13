
"""JSON and client-ready Markdown exporters for MarketBrief."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping


# Fields intentionally excluded from the client-facing Markdown.
_PRIVATE_OR_INTERNAL_KEYS = {
    "description",
    "raw_description",
    "audit_metadata",
    "raw_payload",
    "messages",
    "analysis_errors",
    "extracted_skills",
    "employer_posting_ids",
    "supporting_posting_ids",
    "clarification_qa",
    "pending_questions",
    "api_error",
    "http_requests_used",
}

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EMAIL = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    flags=re.IGNORECASE,
)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")


def _plain(value: Any) -> Any:
    """Convert Pydantic models and common Python values to JSON-compatible data."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)

    if hasattr(value, "model_dump_json"):
        return json.loads(value.model_dump_json(exclude_none=True))

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in value]

    if isinstance(value, float):
        # JSON does not permit NaN or infinity.
        if value != value or value in (float("inf"), float("-inf")):
            return None

    return value


def _sanitize_text(value: Any, *, redact_contacts: bool = True) -> str:
    """Normalize untrusted text before placing it in a client-facing report."""
    text = unicodedata.normalize("NFKC", str(value))
    text = _CONTROL_CHARS.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.strip()

    if redact_contacts:
        text = _EMAIL.sub("[redacted email]", text)
        text = _PHONE.sub("[redacted phone]", text)

    return text


def _markdown_cell(value: Any) -> str:
    text = _sanitize_text(value).replace("\n", " ")
    return text.replace("|", r"\|")


def _get(data: Any, *keys: str, default: Any = None) -> Any:
    """Get the first present key/attribute from several possible schema names."""
    for key in keys:
        if isinstance(data, Mapping) and key in data:
            return data[key]
        if hasattr(data, key):
            return getattr(data, key)
    return default


def _format_number(value: Any, digits: int = 1) -> str:
    if value is None:
        return "Not available"

    try:
        number = float(value)
        return f"{number:,.{digits}f}"
    except (TypeError, ValueError):
        return _sanitize_text(value)


def _format_percent(value: Any) -> str:
    if value is None:
        return "Not available"
    return f"{_format_number(value)}%"


def _format_currency(value: Any, currency: str) -> str:
    if value is None:
        return "Not available"
    return f"{_sanitize_text(currency)} {_format_number(value, 0)}"


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    return [value]


def _safe_mapping(value: Any) -> dict[str, Any]:
    value = _plain(value)
    return value if isinstance(value, dict) else {}


def render_brief_json(brief: Any, *, indent: int = 2) -> str:
    """Serialize a MarketBrief to JSON without dropping structured evidence."""
    data = _plain(brief)

    return json.dumps(
        data,
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
    )


def render_brief_markdown(brief: Any) -> str:
    """Render a sanitized, client-ready Markdown market brief.

    Raw job descriptions, internal state, debug fields, and audit metadata are
    not rendered. Evidence references are rendered as source links.
    """
    data = _safe_mapping(brief)

    role = _get(data, "role", "target_role", default="Target role")
    location = _get(data, "location", "target_location", default="Target location")
    generated_at = _get(data, "generated_at", "created_at", "report_date")
    summary = _get(
        data,
        "executive_summary",
        "market_summary",
        "summary",
        default="",
    )

    lines: list[str] = [
        f"# Talent Market Brief: {_sanitize_text(role)}",
        "",
        f"**Location:** {_sanitize_text(location)}",
    ]

    if generated_at:
        lines.append(f"**Generated:** {_sanitize_text(generated_at)}")

    lines.extend(["", "---", ""])

    if summary:
        lines.extend(["## Executive Summary", "", _sanitize_text(summary), ""])

    # Compensation
    compensation = _safe_mapping(_get(data, "compensation", "compensation_stats"))
    if compensation:
        currency = _get(compensation, "currency", default="USD")
        disclosure_pct = _get(compensation, "disclosure_pct")
        total = _get(compensation, "total_postings")
        disclosed = _get(compensation, "disclosed_count")

        lines.extend(["## Compensation", ""])
        lines.append(f"- **Currency:** {_sanitize_text(currency)}")
        lines.append(
            f"- **Salary disclosure:** {_format_percent(disclosure_pct)}"
        )

        if disclosed is not None and total is not None:
            lines.append(f"- **Disclosed postings:** {disclosed} of {total}")

        min_band = _safe_mapping(
            _get(compensation, "minimum_salary_distribution", "min_distribution")
        )
        max_band = _safe_mapping(
            _get(compensation, "maximum_salary_distribution", "max_distribution")
        )

        if min_band:
            lines.append(
                "- **Advertised salary minimums (annual):** "
                f"P25 {_format_currency(_get(min_band, 'p25'), currency)}, "
                f"median {_format_currency(_get(min_band, 'median'), currency)}, "
                f"P75 {_format_currency(_get(min_band, 'p75'), currency)}"
            )

        if max_band:
            lines.append(
                "- **Advertised salary maximums (annual):** "
                f"P25 {_format_currency(_get(max_band, 'p25'), currency)}, "
                f"median {_format_currency(_get(max_band, 'median'), currency)}, "
                f"P75 {_format_currency(_get(max_band, 'p75'), currency)}"
            )

        midpoint = _get(compensation, "midpoint_median")
        if midpoint is not None:
            lines.append(
                "- **Median advertised range midpoint:** "
                f"{_format_currency(midpoint, currency)}"
            )

        methodology = _get(compensation, "methodology_note")
        if methodology:
            lines.extend(["", _sanitize_text(methodology)])

        lines.append("")

    # Employer demand
    employers = _as_list(
        _get(data, "employer_demand", "top_employers", "employers")
    )
    if employers:
        lines.extend(["## Employer Demand", "", "| Employer | Postings |", "|---|---:|"])

        for employer in employers:
            name = _get(employer, "employer", "company", "name", default="Unknown")
            count = _get(employer, "posting_count", "count", default="—")
            lines.append(f"| {_markdown_cell(name)} | {_markdown_cell(count)} |")

        lines.append("")

    # Skill demand
    skills = _as_list(_get(data, "skill_demand", "top_skills", "skills"))
    if skills:
        lines.extend(["## In-Demand Skills", "", "| Skill | Postings |", "|---|---:|"])

        for skill in skills:
            name = _get(skill, "skill", "name", default="Unknown")
            count = _get(skill, "posting_count", "count", default="—")
            lines.append(f"| {_markdown_cell(name)} | {_markdown_cell(count)} |")

        lines.append("")

    # Insights
    insights = _as_list(_get(data, "insights", "market_insights"))
    if insights:
        lines.extend(["## Market Insights", ""])

        for insight in insights:
            title = _get(insight, "title", "headline", default="Market insight")
            detail = _get(
                insight,
                "description",
                "detail",
                "finding",
                default="",
            )
            confidence = _get(insight, "confidence")

            lines.append(f"### {_sanitize_text(title)}")
            if detail:
                lines.append(_sanitize_text(detail))
            if confidence:
                lines.append(f"**Confidence:** {_sanitize_text(confidence)}")
            lines.append("")

    # Recommendations
    recommendations = _get(data, "recommendations", default=None)
    if recommendations:
        rec_data = _safe_mapping(recommendations)
        lines.extend(["## Recommendations", ""])

        # Support both a list of recommendations and a structured object.
        if isinstance(recommendations, (list, tuple)):
            rec_items = list(recommendations)
        else:
            rec_items = []
            for key in ("actions", "items", "recommendations"):
                rec_items.extend(_as_list(rec_data.get(key)))

            if not rec_items:
                rec_items = [
                    {"title": key.replace("_", " ").title(), "description": value}
                    for key, value in rec_data.items()
                    if value is not None
                    and key not in _PRIVATE_OR_INTERNAL_KEYS
                    and not isinstance(value, (dict, list))
                ]

        for item in rec_items:
            if isinstance(item, Mapping):
                title = _get(item, "title", "action", "recommendation", default="")
                detail = _get(item, "description", "rationale", "detail", default="")
                text = " — ".join(
                    part for part in (_sanitize_text(title), _sanitize_text(detail))
                    if part
                )
            else:
                text = _sanitize_text(item)

            if text:
                lines.append(f"- {text}")

        lines.append("")

    # Evidence references: source links only, not internal IDs or raw descriptions.
    evidence = _as_list(
        _get(data, "evidence_references", "evidence", "sources")
    )
    if evidence:
        lines.extend(["## Evidence Sources", ""])

        seen_urls: set[str] = set()
        for reference in evidence:
            url = _get(reference, "url")
            source = _get(reference, "source", default="Source")
            observed_at = _get(reference, "observed_at")

            if not url:
                continue

            safe_url = _sanitize_text(url, redact_contacts=False)
            if safe_url in seen_urls:
                continue
            seen_urls.add(safe_url)

            label = _sanitize_text(source)
            if observed_at:
                label += f" — observed {_sanitize_text(observed_at)}"

            # Only render HTTP(S) links.
            if safe_url.lower().startswith(("https://", "http://")):
                lines.append(f"- [{label}]({safe_url})")

        lines.append("")

    # Run notes: publish only human-readable assumptions/limitations.
    run_notes = _safe_mapping(_get(data, "run_notes", "notes"))
    public_notes = []

    for key in ("assumptions", "limitations", "warnings"):
        for note in _as_list(run_notes.get(key)):
            if note:
                public_notes.append(_sanitize_text(note))

    if public_notes:
        lines.extend(["## Assumptions and Limitations", ""])
        for note in public_notes:
            lines.append(f"- {note}")
        lines.append("")

    footer = _get(data, "disclaimer", default=None)
    if footer:
        lines.extend(["---", "", _sanitize_text(footer), ""])

    return "\n".join(lines).strip() + "\n"


def export_brief(
    brief: Any,
    output_dir: str | Path = "outputs",
    *,
    json_filename: str = "brief.json",
    markdown_filename: str = "brief.md",
) -> tuple[Path, Path]:
    """Write brief.json and brief.md and return both output paths."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    json_path = destination / json_filename
    markdown_path = destination / markdown_filename

    json_path.write_text(
        render_brief_json(brief),
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_brief_markdown(brief),
        encoding="utf-8",
    )

    return json_path, markdown_path


# Explicit aliases for callers that prefer exporter-style names.
render_json = render_brief_json
render_markdown = render_brief_markdown
