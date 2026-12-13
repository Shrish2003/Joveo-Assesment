"""Deterministic posting deduplication (API_AND_DATA_SPECIFICATION.md §3)."""

from __future__ import annotations

import re
from datetime import datetime, timezone

from talent_scout.schemas.posting import JobPosting

_PUNCT_RE = re.compile(r"[^\w\s]")
_COMPANY_SUFFIXES = frozenset({"ltd", "limited", "inc", "llc", "pvt", "private"})


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def normalize_company(name: str | None) -> str:
    """Normalize employer name and drop standard corporate suffixes."""
    if not name:
        return ""
    tokens = [tok for tok in normalize_text(name).split() if tok not in _COMPANY_SUFFIXES]
    return " ".join(tokens)


def posting_fingerprint(posting: JobPosting) -> str:
    """Build deterministic fingerprint: title | company | location | first 100 chars of description."""
    return "|".join(
        [
            normalize_text(posting.title),
            normalize_company(posting.company),
            normalize_text(posting.location_label),
            normalize_text(posting.description)[:100],
        ]
    )


def _has_disclosed_salary(posting: JobPosting) -> bool:
    return (
        posting.salary_is_predicted is False
        and (posting.salary_min is not None or posting.salary_max is not None)
    )


def _has_any_salary(posting: JobPosting) -> bool:
    return posting.salary_min is not None or posting.salary_max is not None


def _sort_key(posting: JobPosting) -> tuple[bool, bool, float]:
    created_ts = (
        posting.created.timestamp()
        if posting.created is not None
        else datetime.min.replace(tzinfo=timezone.utc).timestamp()
    )
    return (_has_disclosed_salary(posting), _has_any_salary(posting), created_ts)


def merge_by_id(existing: list[JobPosting], incoming: list[JobPosting]) -> list[JobPosting]:
    """Merge postings by unique `id` (query overlap; not counted as duplicates_removed)."""
    by_id: dict[str, JobPosting] = {p.id: p for p in existing}
    for posting in incoming:
        prev = by_id.get(posting.id)
        if prev is None or _sort_key(posting) > _sort_key(prev):
            by_id[posting.id] = posting
    return list(by_id.values())


def dedupe_postings(postings: list[JobPosting]) -> tuple[list[JobPosting], int]:
    """Collapse postings sharing a fingerprint, preferring stated salary and newest date."""
    best_by_fp: dict[str, JobPosting] = {}
    for posting in postings:
        fp = posting_fingerprint(posting)
        prev = best_by_fp.get(fp)
        if prev is None or _sort_key(posting) > _sort_key(prev):
            best_by_fp[fp] = posting

    kept = list(best_by_fp.values())
    duplicates_removed = len(postings) - len(kept)
    return kept, duplicates_removed
