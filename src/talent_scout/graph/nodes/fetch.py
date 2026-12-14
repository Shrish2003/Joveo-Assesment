"""Job fetching and deterministic fallback nodes (AGENT_WORKFLOW.md §§2, 6)."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from talent_scout.graph.state import ScoutState
from talent_scout.integrations.llm import tool_model
from talent_scout.logging_setup import redact_secrets
from talent_scout.prompts import FETCH_SYSTEM
from talent_scout.schemas.posting import SearchResult
from talent_scout.schemas.search import SearchPlan
from talent_scout.tools.jobs import search_jobs

logger = logging.getLogger(__name__)


def queries_from_plan(plan: SearchPlan) -> list[dict[str, Any]]:
    """Build one `search_jobs` argument dict per active title variant in `plan`."""
    return [
        {
            "what": title,
            "country_code": plan.country_code,
            "where": plan.where,
            "distance_km": plan.distance_km,
            "max_days_old": plan.max_days_old,
            "pages": 1,
        }
        for title in plan.title_variants
    ]


def _enforce_plan_country(ai_msg: AIMessage, country_code: str) -> AIMessage:
    """Force `country_code` on emitted tool calls to match the search plan."""
    tool_calls = getattr(ai_msg, "tool_calls", None)
    if not tool_calls:
        return ai_msg
    updated_calls = []
    for call in tool_calls:
        args = dict(call.get("args") or {})
        args["country_code"] = country_code
        updated_calls.append({**call, "args": args})
    return ai_msg.model_copy(update={"tool_calls": updated_calls})


def fetch_agent(
    state: ScoutState,
    *,
    llm: Any = None,
    search_tool: Any = None,
) -> dict[str, Any]:
    """Read `plan`, `messages`, `tool_rounds`; invoke tool-bound LLM and return `messages` + `tool_rounds`."""
    plan = state["plan"]
    existing_messages = state.get("messages", [])
    current_round = state.get("tool_rounds", 0)
    tool = search_tool or search_jobs

    new_messages: list[Any] = []
    if not existing_messages or current_round == 0:
        sys_msg = SystemMessage(content=FETCH_SYSTEM.format(target=plan.target_postings))
        human_msg = HumanMessage(content=plan.model_dump_json())
        prompt_messages: list[Any] = [sys_msg, human_msg]
        new_messages.extend([sys_msg, human_msg])
    else:
        prompt_messages = list(existing_messages)

    try:
        ai_msg = tool_model([tool], llm=llm).invoke(prompt_messages)
    except Exception as exc:  # noqa: BLE001 - WF §6: record error, append no AI message
        safe_err = redact_secrets(str(exc))
        logger.warning("Fetch model failed on round %d: %s", current_round + 1, safe_err)
        return {
            "tool_rounds": current_round + 1,
            "errors": [f"Fetch model error: {safe_err}"],
        }

    if isinstance(ai_msg, AIMessage):
        ai_msg = _enforce_plan_country(ai_msg, plan.country_code)

    new_messages.append(ai_msg)
    return {
        "messages": new_messages,
        "tool_rounds": current_round + 1,
    }


def fallback_search(state: ScoutState, *, search_tool: Any = None) -> dict[str, Any]:
    """Invoke `search_jobs` directly from `plan` when the model produced no tool results."""
    plan = state["plan"]
    tool = search_tool or search_jobs
    results: list[SearchResult] = []

    for idx, args in enumerate(queries_from_plan(plan)):
        msg = tool.invoke(
            {
                "type": "tool_call",
                "id": f"fallback-{idx}",
                "name": getattr(tool, "name", "search_jobs"),
                "args": args,
            }
        )
        artifact = getattr(msg, "artifact", None)
        if isinstance(artifact, SearchResult):
            results.append(artifact)

    assumption = "The model produced no search; searches were run from the plan."
    return {
        "fallback_results": results,
        "assumptions": [] if assumption in state.get("assumptions", []) else [assumption],
    }
