"""Posting processing, deduplication, relevance filtering, and broadening nodes (WF §§2, 7)."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from talent_scout.graph.state import ScoutState
from talent_scout.schemas.posting import JobPosting, SearchResult
from talent_scout.schemas.search import SearchAttempt
from talent_scout.services.dedupe import dedupe_postings, merge_by_id
from talent_scout.services.relevance import filter_relevant, significant_words

_MODIFIER_WORDS_RE = re.compile(r"\b(entry|mid|senior|lead|remote|hybrid)\b", re.IGNORECASE)


def _collect_search_results(state: ScoutState) -> list[SearchResult]:
    """Extract SearchResult artifacts from ToolMessages and fallback_results."""
    results: list[SearchResult] = []
    for msg in state.get("messages", []):
        if isinstance(msg, ToolMessage):
            artifact = getattr(msg, "artifact", None)
            if isinstance(artifact, SearchResult):
                results.append(artifact)
    for res in state.get("fallback_results", []):
        if isinstance(res, SearchResult):
            results.append(res)
    return results


def _newest_first_key(posting: JobPosting) -> float:
    if posting.created is None:
        return datetime.min.replace(tzinfo=timezone.utc).timestamp()
    return posting.created.timestamp()


def _strip_modifiers(title: str) -> str:
    cleaned = _MODIFIER_WORDS_RE.sub(" ", title)
    return " ".join(cleaned.split())


def process_postings(state: ScoutState) -> dict[str, Any]:
    """Merge, dedupe, filter, and cap postings; record SearchAttempt and detect total failure."""
    plan = state["plan"]
    retry_count = state.get("retry_count", 0)
    results = _collect_search_results(state)

    incoming: list[JobPosting] = []
    errors: list[str] = []
    api_total = state.get("api_total")
    queries: list[str] = []

    for res in results:
        if res.query:
            queries.append(res.query)
        if res.error:
            errors.append(f"Search '{res.query}': {res.error}")
        if res.error is None and res.api_total is not None:
            if api_total is None or res.api_total > api_total:
                api_total = res.api_total
        incoming.extend(res.postings)

    merged_raw = merge_by_id(state.get("raw_postings", []), incoming)
    deduped, duplicates_removed = dedupe_postings(merged_raw)
    relevant = filter_relevant(deduped, plan.title_variants, plan.exclude_terms)
    relevant.sort(key=_newest_first_key, reverse=True)
    relevant = relevant[: plan.target_postings]

    change_desc = "initial search" if retry_count == 0 else f"broaden retry {retry_count}"
    attempt = SearchAttempt(
        attempt=retry_count,
        queries=queries,
        change=change_desc,
        cumulative_relevant=len(relevant),
    )

    prior_errors = state.get("errors", [])
    all_failed = (
        (bool(results) and all(r.error is not None for r in results) and len(merged_raw) == 0)
        or (not results and len(merged_raw) == 0 and bool(prior_errors))
    )
    update: dict[str, Any] = {
        "raw_postings": merged_raw,
        "relevant_postings": relevant,
        "duplicates_removed": duplicates_removed,
        "api_total": api_total,
        "search_attempts": [attempt],
        "errors": errors,
    }
    if all_failed:
        failure_details = "; ".join(errors or prior_errors)
        update["failure"] = f"All job searches failed ({failure_details})."
    return update


def broaden_search(state: ScoutState) -> dict[str, Any]:
    """Advance the deterministic broaden ladder, clear messages/fallback_results, and increment retry_count."""
    plan = state["plan"]
    next_retry = state.get("retry_count", 0) + 1

    if next_retry == 1:
        primary_words = significant_words(plan.title_variants[0]) if plan.title_variants else set()
        valid_broader = [
            bt
            for bt in plan.broader_titles
            if len(primary_words) < 2 or len(significant_words(bt)) >= 2
        ]
        combined_titles = list(dict.fromkeys([*plan.title_variants, *valid_broader]))[:8]
        new_plan = plan.model_copy(
            update={
                "title_variants": combined_titles or plan.title_variants,
                "max_days_old": max(plan.max_days_old, 60),
                "distance_km": max(plan.distance_km, 75),
            }
        )
    else:
        normalized = state.get("normalized")
        base_titles = list(plan.title_variants)
        if normalized is not None and normalized.role_title:
            base_titles.insert(0, normalized.role_title)
        stripped = [_strip_modifiers(t) for t in base_titles]
        cleaned_titles = list(dict.fromkeys([t for t in stripped if t]))[:8]
        new_plan = plan.model_copy(
            update={
                "title_variants": cleaned_titles or plan.title_variants,
                "where": plan.broader_where,
                "max_days_old": 90,
            }
        )

    return {
        "plan": new_plan,
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
        "fallback_results": [],
        "tool_rounds": 0,
        "retry_count": next_retry,
    }
