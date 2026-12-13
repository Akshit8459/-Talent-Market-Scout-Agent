
"""Deterministic skill alias canonicalization and deduplication."""

import re
from collections.abc import Iterable


SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql db": "PostgreSQL",
    "postgresql database": "PostgreSQL",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "nodejs": "Node.js",
    "node js": "Node.js",
    "node.js": "Node.js",
    "reactjs": "React",
    "react.js": "React",
    "react js": "React",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "next js": "Next.js",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "py": "Python",
    "python3": "Python",
    "pytorch framework": "PyTorch",
    "torch": "PyTorch",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "tf": "TensorFlow",
    "tensorflow framework": "TensorFlow",
    "amazon web services": "AWS",
    "google cloud platform": "GCP",
    "microsoft azure": "Azure",
    "lang chain": "LangChain",
    "lang graph": "LangGraph",
}


def normalize_skill_key(skill: str) -> str:
    """Normalize a skill string for alias lookup."""
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^a-z0-9.+#]+", " ", skill.casefold()),
    ).strip()


def canonicalize_skill(skill: str) -> str | None:
    """Return a canonical skill name, or None for empty input."""

    if not isinstance(skill, str):
        return None

    cleaned = skill.strip()
    if not cleaned:
        return None

    key = normalize_skill_key(cleaned)

    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]

    # Preserve the original readable spelling for unknown skills.
    return cleaned


def canonicalize_skills(
    skills: Iterable[str],
) -> list[str]:
    """
    Canonicalize and deduplicate a skill collection.

    Output order follows first occurrence.
    """

    result: list[str] = []
    seen: set[str] = set()

    for raw_skill in skills:
        canonical = canonicalize_skill(raw_skill)

        if canonical is None:
            continue

        key = normalize_skill_key(canonical)

        if key in seen:
            continue

        seen.add(key)
        result.append(canonical)

    return result


def canonicalize_posting_skills(
    posting_skills: dict[str, Iterable[str]],
) -> dict[str, list[str]]:
    """
    Canonicalize skills independently for each posting.

    A skill is counted at most once within one posting. The same skill
    can still appear across different postings.
    """

    return {
        posting_id: canonicalize_skills(skills)
        for posting_id, skills in posting_skills.items()
    }
