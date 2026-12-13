
"""Evidence provenance validation for generated market briefs.

Every evidence reference and supporting posting ID must resolve to the
deduplicated postings collected by the Scout pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit, urlunsplit


@dataclass(frozen=True)
class ProvenanceIssue:
    """One provenance validation failure."""

    code: str
    message: str
    posting_id: str | None = None
    path: str | None = None


@dataclass
class ProvenanceReport:
    """Result of auditing a MarketBrief against collected postings."""

    valid: bool
    checked_references: int = 0
    checked_supporting_ids: int = 0
    issues: list[ProvenanceIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        """Human-readable validation errors."""
        return [issue.message for issue in self.issues]

    def raise_for_errors(self) -> None:
        if not self.valid:
            raise ProvenanceError(self)


class ProvenanceError(ValueError):
    """Raised when a brief contains unsupported evidence."""

    def __init__(self, report: ProvenanceReport):
        self.report = report
        details = "\n".join(f"- {item.message}" for item in report.issues)
        super().__init__(f"Market brief provenance validation failed:\n{details}")


def _to_plain(value: Any) -> Any:
    """Convert Pydantic models and common containers into traversable values."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="python")

    if isinstance(value, Mapping):
        return dict(value)

    if isinstance(value, (list, tuple, set)):
        return list(value)

    return value


def _walk(value: Any, path: str = "brief"):
    """Yield every nested mapping/list item with its path."""
    value = _to_plain(value)

    if isinstance(value, Mapping):
        yield path, value

        for key, child in value.items():
            yield from _walk(child, f"{path}.{key}")

    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk(child, f"{path}[{index}]")


def _normalize_url(value: Any) -> str | None:
    if value is None:
        return None

    raw = str(value).strip()
    if not raw:
        return None

    try:
        parsed = urlsplit(raw)
        if not parsed.scheme or not parsed.netloc:
            return raw.rstrip("/")

        return urlunsplit(
            (
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                parsed.path.rstrip("/"),
                parsed.query,
                "",  # Fragments do not identify a different job posting.
            )
        )
    except ValueError:
        return raw.rstrip("/")


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None

    if isinstance(value, datetime):
        result = value
    else:
        try:
            result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None

    # Treat naive timestamps as UTC so comparisons are deterministic.
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)

    return result.astimezone(timezone.utc)


def _timestamps_match(left: Any, right: Any) -> bool:
    left_dt = _parse_datetime(left)
    right_dt = _parse_datetime(right)

    if left_dt is None or right_dt is None:
        return str(left) == str(right)

    return left_dt == right_dt


def _get_posting_value(posting: Any, key: str) -> Any:
    if isinstance(posting, Mapping):
        return posting.get(key)
    return getattr(posting, key, None)


def _posting_index(deduped_postings: Iterable[Any]) -> dict[str, Any]:
    """Index postings by their stable ID; duplicate IDs are rejected."""
    index: dict[str, Any] = {}

    for posting in deduped_postings:
        posting_id = _get_posting_value(posting, "id")

        if posting_id is None or not str(posting_id).strip():
            raise ValueError("A deduplicated posting is missing its ID.")

        posting_id = str(posting_id)

        if posting_id in index:
            raise ValueError(
                f"Duplicate posting ID in deduped_postings: {posting_id}"
            )

        index[posting_id] = posting

    return index


def audit_provenance(
    brief: Any,
    deduped_postings: Iterable[Any],
) -> ProvenanceReport:
    """Audit evidence references and supporting IDs in a generated brief.

    Checks:
    - Every EvidenceReference resolves to a deduplicated posting.
    - Reference URL, source and observed_at match the posting.
    - Exact duplicate evidence references are rejected.
    - Every nested ``supporting_posting_ids`` value resolves.
    - Duplicate supporting IDs within one list are rejected.

    The function returns a report instead of raising, allowing callers to
    log or inspect all errors in one pass.
    """
    postings = list(deduped_postings)
    index = _posting_index(postings)

    issues: list[ProvenanceIssue] = []
    checked_references = 0
    checked_supporting_ids = 0
    seen_references: set[tuple[str, str | None, str | None, str | None]] = set()

    def add_issue(
        code: str,
        message: str,
        posting_id: str | None = None,
        path: str | None = None,
    ) -> None:
        issues.append(
            ProvenanceIssue(
                code=code,
                message=message,
                posting_id=posting_id,
                path=path,
            )
        )

    for path, item in _walk(brief):
        # EvidenceReference-shaped mapping.
        is_evidence_reference = (
            "posting_id" in item
            and "url" in item
            and "source" in item
            and "observed_at" in item
        )

        if is_evidence_reference:
            checked_references += 1

            posting_id = str(item.get("posting_id", "")).strip()
            if not posting_id:
                add_issue(
                    "missing_reference_id",
                    f"Evidence reference has no posting_id at {path}.",
                    path=path,
                )
                continue

            posting = index.get(posting_id)
            if posting is None:
                add_issue(
                    "unknown_reference",
                    f"Evidence reference points to unknown posting '{posting_id}'.",
                    posting_id,
                    path,
                )
                continue

            expected_url = _normalize_url(_get_posting_value(posting, "url"))
            actual_url = _normalize_url(item.get("url"))

            expected_source = str(
                _get_posting_value(posting, "source") or ""
            ).strip().lower()
            actual_source = str(item.get("source") or "").strip().lower()

            expected_time = _get_posting_value(posting, "observed_at")
            actual_time = item.get("observed_at")

            if actual_url != expected_url:
                add_issue(
                    "url_mismatch",
                    f"Evidence URL does not match posting '{posting_id}'.",
                    posting_id,
                    path,
                )

            if actual_source != expected_source:
                add_issue(
                    "source_mismatch",
                    f"Evidence source does not match posting '{posting_id}'.",
                    posting_id,
                    path,
                )

            if not _timestamps_match(actual_time, expected_time):
                add_issue(
                    "timestamp_mismatch",
                    f"Evidence timestamp does not match posting '{posting_id}'.",
                    posting_id,
                    path,
                )

            reference_key = (
                posting_id,
                actual_url,
                actual_source,
                str(actual_time),
            )
            if reference_key in seen_references:
                add_issue(
                    "duplicate_reference",
                    f"Duplicate evidence reference for posting '{posting_id}'.",
                    posting_id,
                    path,
                )
            else:
                seen_references.add(reference_key)

        # Supporting IDs can appear in compensation, skills, employers,
        # insights, recommendations, or other nested brief sections.
        if "supporting_posting_ids" in item:
            values = item["supporting_posting_ids"]

            if values is None:
                values = []
            elif isinstance(values, str):
                values = [values]

            if not isinstance(values, (list, tuple, set)):
                add_issue(
                    "invalid_supporting_ids",
                    f"supporting_posting_ids must be a list at {path}.",
                    path=path,
                )
                continue

            local_seen: set[str] = set()

            for raw_id in values:
                checked_supporting_ids += 1
                posting_id = str(raw_id).strip()

                if not posting_id:
                    add_issue(
                        "empty_supporting_id",
                        f"An empty supporting posting ID was found at {path}.",
                        path=path,
                    )
                elif posting_id in local_seen:
                    add_issue(
                        "duplicate_supporting_id",
                        f"Duplicate supporting posting ID '{posting_id}' at {path}.",
                        posting_id,
                        path,
                    )
                elif posting_id not in index:
                    add_issue(
                        "unknown_supporting_id",
                        f"Supporting posting ID '{posting_id}' does not exist.",
                        posting_id,
                        path,
                    )

                local_seen.add(posting_id)

    return ProvenanceReport(
        valid=not issues,
        checked_references=checked_references,
        checked_supporting_ids=checked_supporting_ids,
        issues=issues,
    )


def validate_provenance(
    brief: Any,
    deduped_postings: Iterable[Any],
) -> ProvenanceReport:
    """Public validation alias."""
    return audit_provenance(brief, deduped_postings)


def assert_valid_provenance(
    brief: Any,
    deduped_postings: Iterable[Any],
) -> ProvenanceReport:
    """Audit provenance and raise ProvenanceError if anything is invalid."""
    report = audit_provenance(brief, deduped_postings)
    report.raise_for_errors()
    return report
