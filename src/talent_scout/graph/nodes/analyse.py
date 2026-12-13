"""Parallel skill extraction and deterministic metrics computation nodes (WF §§2, 8)."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.config import SUPPORTED_COUNTRIES, get_settings
from talent_scout.graph.state import ScoutState
from talent_scout.integrations.fx import get_fx_rate
from talent_scout.integrations.llm import structured
from talent_scout.logging_setup import redact_secrets
from talent_scout.prompts import EXTRACTION_SYSTEM
from talent_scout.schemas.analysis import (
    BatchExtraction,
    MarketMetrics,
    PostingSkills,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.services.demand import compute_demand_metrics
from talent_scout.services.salary import compute_salary_metrics
from talent_scout.services.skills import aggregate_skills, filter_hallucinated_skills

logger = logging.getLogger(__name__)


def extract_batch(state: dict[str, Any], *, llm: Any = None) -> dict[str, Any]:
    """Read Send payload (`batch_index`, `batch`, `role`); extract & verify skills per posting."""
    batch_index = int(state.get("batch_index", 0))
    batch: list[JobPosting] = list(state.get("batch", []))
    role = str(state.get("role", ""))

    if not batch:
        return {"extractions": []}

    by_id = {p.id: p for p in batch}
    ads_payload = [
        {
            "id": p.id,
            "title": p.title,
            "description": (p.description or "")[:600],
        }
        for p in batch
    ]
    human_content = (
        f"Target role: {role}\n"
        f"<ads>\n{json.dumps(ads_payload, ensure_ascii=False)}\n</ads>"
    )
    messages = [
        SystemMessage(content=EXTRACTION_SYSTEM),
        HumanMessage(content=human_content),
    ]

    try:
        result: BatchExtraction = structured(BatchExtraction, llm=llm).invoke(messages)
    except Exception as exc:  # noqa: BLE001 - WF §8: batch failure returns batch_errors
        safe_err = redact_secrets(str(exc))
        logger.warning("Extraction batch %d failed: %s", batch_index, safe_err)
        return {"batch_errors": [f"Batch {batch_index} failed: {safe_err}"]}

    verified: list[PostingSkills] = []
    for item in result.items:
        posting = by_id.get(item.posting_id)
        if posting is None:
            continue
        kept_skills = filter_hallucinated_skills(posting, item.skills)
        verified.append(PostingSkills(posting_id=posting.id, skills=kept_skills))

    return {"extractions": verified}


def compute_metrics(
    state: ScoutState,
    *,
    fx_fetcher: Callable[[str, str], Any] | None = None,
) -> dict[str, Any]:
    """Read collected/relevant postings and extractions; write deterministic `metrics` and `assumptions`."""
    settings = get_settings()
    raw_postings = state.get("raw_postings", [])
    relevant_postings = state.get("relevant_postings", [])
    duplicates_removed = state.get("duplicates_removed", 0)
    api_total = state.get("api_total")
    extractions = state.get("extractions", [])
    batch_errors = state.get("batch_errors", [])
    request = state.get("request")
    normalized = state.get("normalized")

    demand = compute_demand_metrics(
        raw_postings=raw_postings,
        relevant_postings=relevant_postings,
        duplicates_removed=duplicates_removed,
        api_reported_matches=api_total,
    )

    country_code = normalized.country_code.lower() if normalized else "us"
    source_currency = SUPPORTED_COUNTRIES.get(country_code, "USD")
    target_currency = (request.currency if request and request.currency else source_currency).upper()

    fx_info = None
    if target_currency != source_currency and relevant_postings:
        fetcher = fx_fetcher or get_fx_rate
        fx_info = fetcher(source_currency, target_currency)

    salary, salary_notes = compute_salary_metrics(
        relevant_postings=relevant_postings,
        source_currency=source_currency,
        target_currency=target_currency,
        fx=fx_info,
        salary_period_setting=settings.adzuna_salary_period,
    )

    skills = aggregate_skills(
        postings=relevant_postings,
        extractions=extractions,
        failed_batches=len(batch_errors),
    )

    return {
        "metrics": MarketMetrics(demand=demand, salary=salary, skills=skills),
        "assumptions": salary_notes,
    }
