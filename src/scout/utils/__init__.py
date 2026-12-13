
"""Deterministic analytics utilities."""

from scout.utils.relevance import (
    MIN_RELEVANCE_SCORE,
    WEIGHTS,
    score_and_filter_postings,
    score_posting,
)
from scout.utils.dedupe import (
    dedupe_postings,
    posting_fingerprint,
)
from scout.utils.salary import (
    SalaryNormalizationResult,
    calculate_percentile_band,
    normalize_salary,
    salary_distributions,
)
from scout.utils.skills import (
    canonicalize_posting_skills,
    canonicalize_skill,
    canonicalize_skills,
)

from .provenance import (
    ProvenanceError,
    ProvenanceIssue,
    ProvenanceReport,
    audit_provenance,
    assert_valid_provenance,
    validate_provenance,
)

from .renderer import (
    export_brief,
    render_brief_json,
    render_brief_markdown,
    render_json,
    render_markdown,
)

__all__ = [
    "MIN_RELEVANCE_SCORE",
    "WEIGHTS",
    "score_posting",
    "score_and_filter_postings",
    "dedupe_postings",
    "posting_fingerprint",
    "SalaryNormalizationResult",
    "normalize_salary",
    "calculate_percentile_band",
    "salary_distributions",
    "canonicalize_skill",
    "canonicalize_skills",
    "canonicalize_posting_skills",
]
