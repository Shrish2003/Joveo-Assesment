"""LangGraph StateGraph builder and checkpoint serializer (AGENT_WORKFLOW.md §1, IO §6)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from talent_scout.graph.nodes.analyse import compute_metrics, extract_batch
from talent_scout.graph.nodes.clarify import ask_clarification, assess_request
from talent_scout.graph.nodes.fetch import fallback_search, fetch_agent
from talent_scout.graph.nodes.plan import plan_search, review_plan
from talent_scout.graph.nodes.process import broaden_search, process_postings
from talent_scout.graph.nodes.write_brief import write_brief
from talent_scout.graph.routing import (
    route_clarity,
    route_fetch,
    route_postings,
    route_tools,
)
from talent_scout.graph.state import ScoutState
from talent_scout.schemas import (
    QA,
    BatchExtraction,
    BriefNarrative,
    ClarificationQuestion,
    ClarificationRequest,
    ClarificationResponse,
    ClarityAssessment,
    Confidence,
    DemandMetrics,
    EmployerCount,
    EvidencePosting,
    Fact,
    FxInfo,
    HiringOutlook,
    HiringRequest,
    Insight,
    InsightDraft,
    JobPosting,
    MarketBrief,
    MarketMetrics,
    NormalizedRequest,
    OutlookRating,
    PlanDraft,
    PlanReviewRequest,
    PlanReviewResponse,
    PostingSkills,
    Recommendations,
    RunNotes,
    SalaryBand,
    SalaryMetrics,
    SearchAttempt,
    SearchPlan,
    SearchResult,
    Seniority,
    SkillMetrics,
    SkillStat,
    WorkMode,
)
from talent_scout.tools.jobs import search_jobs

ALLOWED_CHECKPOINT_MODELS = [
    HiringRequest,
    NormalizedRequest,
    ClarificationQuestion,
    ClarificationRequest,
    ClarificationResponse,
    ClarityAssessment,
    QA,
    Seniority,
    WorkMode,
    PlanDraft,
    SearchPlan,
    PlanReviewRequest,
    PlanReviewResponse,
    SearchAttempt,
    JobPosting,
    SearchResult,
    PostingSkills,
    BatchExtraction,
    Confidence,
    OutlookRating,
    EmployerCount,
    DemandMetrics,
    FxInfo,
    SalaryMetrics,
    SkillStat,
    SkillMetrics,
    MarketMetrics,
    Fact,
    InsightDraft,
    BriefNarrative,
    Insight,
    SalaryBand,
    Recommendations,
    HiringOutlook,
    EvidencePosting,
    RunNotes,
    MarketBrief,
]


def build_checkpointer() -> MemorySaver:
    """Create a MemorySaver with explicit Pydantic/Enum allow-list for safe serialization."""
    return MemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MODELS)
    )


def build_graph(
    llm: Any = None,
    search_tool: Any = None,
    checkpointer: Any = None,
):
    """Build and compile the Talent Market Scout StateGraph (S4)."""
    active_tool = search_tool or search_jobs

    def _assess(state: ScoutState) -> dict[str, Any]:
        return assess_request(state, llm=llm)

    def _plan(state: ScoutState) -> dict[str, Any]:
        return plan_search(state, llm=llm)

    def _fetch(state: ScoutState) -> dict[str, Any]:
        return fetch_agent(state, llm=llm, search_tool=active_tool)

    def _fallback(state: ScoutState) -> dict[str, Any]:
        return fallback_search(state, search_tool=active_tool)

    def _extract(state: dict[str, Any]) -> dict[str, Any]:
        return extract_batch(state, llm=llm)

    def _write_brief(state: ScoutState) -> dict[str, Any]:
        return write_brief(state, llm=llm)

    builder = StateGraph(ScoutState)
    builder.add_node("assess_request", _assess)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("plan_search", _plan)
    builder.add_node("review_plan", review_plan)
    builder.add_node("fetch_agent", _fetch)
    builder.add_node("tools", ToolNode([active_tool]))
    builder.add_node("fallback_search", _fallback)
    builder.add_node("process_postings", process_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("extract_batch", _extract)
    builder.add_node("compute_metrics", compute_metrics)
    builder.add_node("write_brief", _write_brief)

    builder.add_edge(START, "assess_request")
    builder.add_conditional_edges(
        "assess_request",
        route_clarity,
        {
            "ask_clarification": "ask_clarification",
            "plan_search": "plan_search",
            "__end__": END,
        },
    )
    builder.add_edge("ask_clarification", "assess_request")
    builder.add_edge("plan_search", "review_plan")
    builder.add_edge("review_plan", "fetch_agent")

    builder.add_conditional_edges(
        "fetch_agent",
        route_fetch,
        {
            "tools": "tools",
            "process_postings": "process_postings",
            "fallback_search": "fallback_search",
        },
    )
    builder.add_conditional_edges(
        "tools",
        route_tools,
        {
            "fetch_agent": "fetch_agent",
            "process_postings": "process_postings",
            "fallback_search": "fallback_search",
        },
    )
    builder.add_edge("fallback_search", "process_postings")
    builder.add_conditional_edges(
        "process_postings",
        route_postings,
        {
            "broaden_search": "broaden_search",
            "extract_batch": "extract_batch",
            "compute_metrics": "compute_metrics",
            "__end__": END,
        },
    )
    builder.add_edge("broaden_search", "fetch_agent")
    builder.add_edge("extract_batch", "compute_metrics")
    builder.add_edge("compute_metrics", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=checkpointer or build_checkpointer())
