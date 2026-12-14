"""Deterministic title relevance filtering (API_AND_DATA_SPECIFICATION.md §3)."""

from __future__ import annotations

import re

from talent_scout.schemas.posting import JobPosting

_PUNCT_RE = re.compile(r"[^\w\s]")
_ABBREV_MAP = {"sr": "senior", "jr": "junior"}
_STOPWORDS = frozenset({"a", "an", "the", "and", "or", "of", "for", "in", "at", "to", "with", "on"})


def _tokenize(text: str) -> set[str]:
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return {_ABBREV_MAP.get(tok, tok) for tok in cleaned.split()}


def significant_words(title: str) -> set[str]:
    """Extract significant lowercase tokens from a title, expanding sr/jr."""
    return _tokenize(title) - _STOPWORDS


def is_relevant(
    posting: JobPosting,
    active_titles: list[str],
    exclude_terms: list[str] | None = None,
) -> bool:
    """Return True if posting title matches at least one active title and no exclude term."""
    title_tokens = _tokenize(posting.title)
    if not title_tokens:
        return False

    for term in exclude_terms or ():
        term_tokens = _tokenize(term)
        if term_tokens and term_tokens.issubset(title_tokens):
            return False

    has_multi_word = any(len(significant_words(t)) >= 2 for t in active_titles)
    for active_title in active_titles:
        req_words = significant_words(active_title)
        if not req_words:
            continue
        if has_multi_word and len(req_words) < 2:
            continue
        if req_words.issubset(title_tokens):
            return True

    return False


def filter_relevant(
    postings: list[JobPosting],
    active_titles: list[str],
    exclude_terms: list[str] | None = None,
) -> list[JobPosting]:
    """Filter postings deterministically using active titles and exclude terms."""
    return [p for p in postings if is_relevant(p, active_titles, exclude_terms)]
