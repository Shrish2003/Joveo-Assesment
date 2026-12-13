"""LangGraph StateGraph builder and checkpoint serializer (AGENT_WORKFLOW.md §1, IO §6)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from talent_scout.graph.nodes.clarify import ask_clarification, assess_request
from talent_scout.graph.nodes.plan import plan_search, review_plan
from talent_scout.graph.routing import route_clarity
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
    search_tool: Any = None,  # reserved for S4 fetch_agent / ToolNode
    checkpointer: Any = None,
):
    """Build and compile the Talent Market Scout StateGraph (S3 skeleton)."""
    del search_tool  # unused until S4

    def _assess(state: ScoutState) -> dict[str, Any]:
        return assess_request(state, llm=llm)

    def _plan(state: ScoutState) -> dict[str, Any]:
        return plan_search(state, llm=llm)

    builder = StateGraph(ScoutState)
    builder.add_node("assess_request", _assess)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("plan_search", _plan)
    builder.add_node("review_plan", review_plan)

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
    builder.add_edge("review_plan", END)

    return builder.compile(checkpointer=checkpointer or build_checkpointer())
