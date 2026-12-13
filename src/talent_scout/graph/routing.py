"""Pure graph routing functions (AGENT_WORKFLOW.md §3)."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Send

from talent_scout.config import MAX_BROADEN_RETRIES, MAX_TOOL_ROUNDS, get_settings
from talent_scout.graph.state import ScoutState
from talent_scout.schemas.posting import SearchResult


def route_clarity(state: ScoutState) -> Literal["ask_clarification", "plan_search", "__end__"]:
    """Route after `assess_request` based on failure or pending clarification questions."""
    if state.get("failure"):
        return "__end__"
    if state.get("pending_questions"):
        return "ask_clarification"
    return "plan_search"


def has_results(state: ScoutState) -> bool:
    """Return True if any ToolMessage in `messages` carries a SearchResult artifact."""
    for msg in state.get("messages", []):
        if isinstance(msg, ToolMessage) and isinstance(getattr(msg, "artifact", None), SearchResult):
            return True
    return False


def route_fetch(state: ScoutState) -> Literal["tools", "process_postings", "fallback_search"]:
    """Route after `fetch_agent` to ToolNode, process_postings, or fallback_search."""
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    if has_results(state):
        return "process_postings"
    return "fallback_search"


def route_tools(state: ScoutState) -> Literal["fetch_agent", "process_postings", "fallback_search"]:
    """Route after `tools` based on remaining tool_rounds and whether results exist."""
    if state.get("tool_rounds", 0) < MAX_TOOL_ROUNDS:
        return "fetch_agent"
    if has_results(state):
        return "process_postings"
    return "fallback_search"


def route_postings(
    state: ScoutState,
) -> Literal["broaden_search", "compute_metrics", "__end__"] | list[Send]:
    """Route after `process_postings` to broaden, compute_metrics, or Send extract_batch."""
    if state.get("failure"):
        return "__end__"
    settings = get_settings()
    relevant = state.get("relevant_postings", [])
    retry_count = state.get("retry_count", 0)
    if len(relevant) < settings.min_relevant_postings and retry_count < MAX_BROADEN_RETRIES:
        return "broaden_search"
    if not relevant:
        return "compute_metrics"

    batch_size = max(1, settings.batch_size)
    normalized = state.get("normalized")
    role = normalized.role_title if normalized else ""
    return [
        Send(
            "extract_batch",
            {
                "batch_index": idx,
                "batch": relevant[offset : offset + batch_size],
                "role": role,
            },
        )
        for idx, offset in enumerate(range(0, len(relevant), batch_size))
    ]
