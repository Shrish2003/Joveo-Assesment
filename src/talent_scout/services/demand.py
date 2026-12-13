"""Deterministic demand and employer metrics (API_AND_DATA_SPECIFICATION.md §6)."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone

from talent_scout.schemas.analysis import DemandMetrics, EmployerCount
from talent_scout.schemas.posting import JobPosting
from talent_scout.services.dedupe import normalize_company


def compute_demand_metrics(
    raw_postings: list[JobPosting],
    relevant_postings: list[JobPosting],
    duplicates_removed: int,
    api_reported_matches: int | None,
    now: datetime | None = None,
) -> DemandMetrics:
    """Compute volume, employer counts (excluding unnamed), and recency metrics."""
    ref_now = now or datetime.now(timezone.utc)

    employer_ids: dict[str, list[str]] = defaultdict(list)
    employer_names: dict[str, Counter[str]] = defaultdict(Counter)
    posted_last_7 = 0
    posted_last_30 = 0
    ages_days: list[float] = []

    for posting in relevant_postings:
        norm_emp = normalize_company(posting.company)
        if norm_emp and posting.company:
            employer_ids[norm_emp].append(posting.id)
            employer_names[norm_emp][posting.company.strip()] += 1

        if posting.created is not None:
            created_utc = (
                posting.created
                if posting.created.tzinfo is not None
                else posting.created.replace(tzinfo=timezone.utc)
            )
            age_days = max(0.0, (ref_now - created_utc).total_seconds() / 86400.0)
            ages_days.append(age_days)
            if age_days <= 7.0:
                posted_last_7 += 1
            if age_days <= 30.0:
                posted_last_30 += 1

    top_employers = [
        EmployerCount(
            name=employer_names[key].most_common(1)[0][0],
            count=len(pids),
            posting_ids=pids,
        )
        for key, pids in employer_ids.items()
    ]
    top_employers.sort(key=lambda e: (-e.count, e.name.lower()))

    median_age = round(statistics.median(ages_days), 1) if ages_days else None

    return DemandMetrics(
        collected=len(raw_postings),
        duplicates_removed=duplicates_removed,
        relevant_postings=len(relevant_postings),
        api_reported_matches=api_reported_matches,
        unique_employers=len(employer_ids),
        top_employers=top_employers[:10],
        posted_last_7_days=posted_last_7,
        posted_last_30_days=posted_last_30,
        median_age_days=median_age,
    )
