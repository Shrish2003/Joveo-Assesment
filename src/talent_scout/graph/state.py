"""LangGraph typed state schema (INPUT_OUTPUT_SCHEMAS.md §6)."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from talent_scout.schemas.analysis import MarketMetrics, PostingSkills
from talent_scout.schemas.brief import MarketBrief
from talent_scout.schemas.posting import JobPosting, SearchResult
from talent_scout.schemas.request import (
    QA,
    ClarificationQuestion,
    HiringRequest,
    NormalizedRequest,
)
from talent_scout.schemas.search import SearchAttempt, SearchPlan


class ScoutState(TypedDict, total=False):
    """Typed state carried through the Talent Market Scout StateGraph."""

    request: HiringRequest
    normalized: NormalizedRequest
    pending_questions: list[ClarificationQuestion]
    clarification_round: int
    qa_log: Annotated[list[QA], operator.add]
    assumptions: Annotated[list[str], operator.add]
    review_plan: bool
    plan: SearchPlan
    messages: Annotated[list[AnyMessage], add_messages]
    tool_rounds: int
    fallback_results: list[SearchResult]
    raw_postings: list[JobPosting]
    relevant_postings: list[JobPosting]
    duplicates_removed: int
    api_total: int | None
    retry_count: int
    search_attempts: Annotated[list[SearchAttempt], operator.add]
    extractions: Annotated[list[PostingSkills], operator.add]
    batch_errors: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    metrics: MarketMetrics
    brief: MarketBrief
    brief_markdown: str
    failure: str
