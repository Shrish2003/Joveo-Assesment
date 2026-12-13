"""Pure graph routing functions (AGENT_WORKFLOW.md §3)."""

from __future__ import annotations

from typing import Literal

from talent_scout.graph.state import ScoutState


def route_clarity(state: ScoutState) -> Literal["ask_clarification", "plan_search", "__end__"]:
    """Route after `assess_request` based on failure or pending clarification questions."""
    if state.get("failure"):
        return "__end__"
    if state.get("pending_questions"):
        return "ask_clarification"
    return "plan_search"
