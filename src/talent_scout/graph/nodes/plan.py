"""Search planning and optional plan-review nodes (AGENT_WORKFLOW.md §§2, 5, 10)."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from talent_scout.graph.state import ScoutState
from talent_scout.integrations.llm import structured
from talent_scout.logging_setup import redact_secrets
from talent_scout.prompts import PLANNING_SYSTEM
from talent_scout.schemas.request import Seniority, WorkMode
from talent_scout.schemas.search import (
    PlanDraft,
    PlanReviewRequest,
    PlanReviewResponse,
    SearchPlan,
)

logger = logging.getLogger(__name__)


def _apply_query_modifiers(
    variants: list[str],
    seniority: Seniority,
    work_mode: WorkMode,
) -> tuple[list[str], list[str]]:
    """Apply seniority prefix to first variant and work_mode to queries per WF §5."""
    assumptions: list[str] = []
    updated = [v.strip() for v in variants if v.strip()]

    if seniority is not Seniority.ANY and updated:
        prefix = seniority.value
        if prefix not in updated[0].lower():
            updated[0] = f"{prefix.capitalize()} {updated[0]}"

    if work_mode in (WorkMode.REMOTE, WorkMode.HYBRID):
        mode_word = work_mode.value
        updated = [
            v if mode_word in v.lower() else f"{v} {mode_word}"
            for v in updated
        ]
    elif work_mode is WorkMode.ONSITE:
        assumptions.append("On-site preference noted; no query filter applied as ads rarely tag on-site.")

    return updated[:8], assumptions


def plan_search(state: ScoutState, *, llm: Any = None) -> dict[str, Any]:
    """Read `normalized` and `request`; write `plan` and any planning `assumptions`."""
    normalized = state["normalized"]
    request = state["request"]

    messages = [
        SystemMessage(content=PLANNING_SYSTEM),
        HumanMessage(content=json.dumps(normalized.model_dump(mode="json"))),
    ]

    assumptions: list[str] = []
    try:
        draft: PlanDraft = structured(PlanDraft, llm=llm).invoke(messages)
        raw_variants = draft.title_variants
        broader_titles = draft.broader_titles
        exclude_terms = draft.exclude_terms
        broader_where = draft.broader_where
    except Exception as exc:  # noqa: BLE001 - TS §8 fallback to single-title plan
        logger.warning("Planning LLM failed, using single-title fallback: %s", redact_secrets(str(exc)))
        raw_variants = [normalized.role_title]
        broader_titles = []
        exclude_terms = []
        broader_where = normalized.region or ""
        assumptions.append("Search plan fell back to the normalized role title after planning LLM error.")

    title_variants, mod_assumptions = _apply_query_modifiers(
        raw_variants,
        normalized.seniority,
        normalized.work_mode,
    )
    assumptions.extend(mod_assumptions)

    where = normalized.city or normalized.region or ""
    plan = SearchPlan(
        title_variants=title_variants or [normalized.role_title],
        broader_titles=broader_titles,
        exclude_terms=exclude_terms,
        country_code=normalized.country_code,
        where=where,
        broader_where=broader_where,
        target_postings=request.target_postings,
    )
    return {"plan": plan, "assumptions": assumptions}


def review_plan(state: ScoutState) -> dict[str, Any]:
    """Optionally pause with `interrupt()` for plan approval/edit when `review_plan` is True."""
    if not state.get("review_plan", False):
        return {}

    current_plan = state["plan"]
    req = PlanReviewRequest(plan=current_plan)
    raw_resume = interrupt(req.model_dump())

    if isinstance(raw_resume, PlanReviewResponse):
        resp = raw_resume
    elif isinstance(raw_resume, dict):
        try:
            resp = PlanReviewResponse.model_validate(raw_resume)
        except Exception:  # noqa: BLE001
            return {}
    else:
        return {}

    if resp.action == "edit" and resp.plan is not None:
        return {"plan": resp.plan}
    return {}
