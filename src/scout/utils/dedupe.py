
"""Deterministic job-posting deduplication."""

import hashlib
import re
from typing import Iterable

from scout.state import JobPosting


def normalize_text(value: str | None) -> str:
    if not value:
        return ""

    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^a-z0-9]+", " ", value.casefold()),
    ).strip()


def posting_fingerprint(posting: JobPosting) -> str:
    """Create a stable fingerprint from title, company and location."""

    components = (
        normalize_text(posting.title),
        normalize_text(posting.company),
        normalize_text(posting.location),
    )

    raw_key = "|".join(components)
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def dedupe_postings(
    postings: Iterable[JobPosting],
) -> list[JobPosting]:
    """
    Deduplicate by source ID first and content fingerprint second.

    If duplicates conflict, retain the posting with the highest
    relevance score. Original ordering is preserved by first occurrence.
    """

    selected: dict[str, JobPosting] = {}
    id_to_key: dict[str, str] = {}
    ordered_keys: list[str] = []

    for posting in postings:
        normalized_id = normalize_text(posting.id)

        # Primary key: source posting ID.
        if normalized_id:
            key = f"id:{normalized_id}"
        else:
            key = f"fingerprint:{posting_fingerprint(posting)}"

        fingerprint = posting_fingerprint(posting)

        # Secondary key: title + company + location.
        existing_key = id_to_key.get(fingerprint)

        if existing_key is not None:
            key = existing_key

        if key not in selected:
            selected[key] = posting
            ordered_keys.append(key)
        elif (
            posting.relevance_score
            > selected[key].relevance_score
        ):
            selected[key] = posting

        id_to_key[normalized_id] = key if normalized_id else key
        id_to_key[fingerprint] = key

    return [selected[key] for key in ordered_keys]
