"""Offline integration tests for S4 fetch loop, processing, and broadening (T-17, T-18, T-19, T-36, T-39)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from talent_scout.graph.builder import build_graph
from talent_scout.graph.nodes.process import process_postings
from talent_scout.schemas import (
    BatchExtraction,
    BriefNarrative,
    ClarityAssessment,
    HiringRequest,
    JobPosting,
    NormalizedRequest,
    PlanDraft,
    SearchPlan,
    SearchResult,
)


class FakeS4LLM:
    """Fake LLM supporting both structured output and tool binding."""

    def __init__(self, clarity: ClarityAssessment, plan: PlanDraft, tool_handler: Any) -> None:
        self._clarity = clarity
        self._plan = plan
        self._tool_handler = tool_handler

    def with_structured_output(self, schema: type) -> RunnableLambda:
        if schema is ClarityAssessment:
            return RunnableLambda(lambda _m: self._clarity)
        if schema is PlanDraft:
            return RunnableLambda(lambda _m: self._plan)
        if schema is BatchExtraction:
            return RunnableLambda(lambda _m: BatchExtraction(items=[]))
        if schema is BriefNarrative:
            return RunnableLambda(
                lambda _m: BriefNarrative(summary="Market brief summary.", insights=[], suggested_title="Data Analyst")
            )
        raise KeyError(schema)

    def bind_tools(self, _tools: Any) -> RunnableLambda:
        return RunnableLambda(self._tool_handler)


def _clear_norm() -> ClarityAssessment:
    return ClarityAssessment(
        is_clear=True,
        normalized=NormalizedRequest(
            role_title="Data Analyst",
            city="Bangalore",
            country_code="in",
            location_label="Bangalore, India",
        ),
    )


def _plan_draft() -> PlanDraft:
    return PlanDraft(
        title_variants=["Data Analyst"],
        broader_titles=["Business Analyst"],
        exclude_terms=["intern"],
        broader_where="Karnataka",
    )


def test_t17_tool_calling_and_target_capping() -> None:
    """T-17: model tool calls executed via ToolNode; >200 postings capped cleanly at target_postings."""
    calls: list[dict[str, Any]] = []

    @tool(response_format="content_and_artifact")
    def fake_search_jobs(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Fake search_jobs tool."""
        calls.append({"what": what, "country_code": country_code, "where": where, "pages": pages})
        postings = [JobPosting(id=f"{what}-{i}", title=f"Data Analyst {i}") for i in range(250)]
        return (f"Found 250 for {what}", SearchResult(query=what, postings=postings, api_total=250))

    round_num = 0

    def _tool_llm(_msgs: Any) -> AIMessage:
        nonlocal round_num
        round_num += 1
        if round_num == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc-1",
                        "name": "fake_search_jobs",
                        "args": {"what": "Data Analyst", "country_code": "zz", "where": "Bangalore"},
                    }
                ],
            )
        return AIMessage(content="Done fetching.")

    graph = build_graph(
        llm=FakeS4LLM(_clear_norm(), _plan_draft(), _tool_llm),
        search_tool=fake_search_jobs,
    )
    out = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore", target_postings=210)},
        {"configurable": {"thread_id": "t17-tool-calling"}},
    )
    assert len(calls) == 1
    assert calls[0]["country_code"] == "in"  # forced to plan's country_code
    assert len(out["raw_postings"]) == 250
    assert len(out["relevant_postings"]) == 210  # capped at target_postings
    assert out["api_total"] == 250
    assert out.get("retry_count", 0) == 0


def test_t18_too_few_postings_broadens_twice_and_clears_messages() -> None:
    """T-18: <30 relevant postings triggers exactly 2 broaden retries, clearing messages each time."""
    seen_wheres: list[str] = []

    @tool(response_format="content_and_artifact")
    def sparse_search(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Sparse fake tool."""
        seen_wheres.append(where)
        postings = [JobPosting(id=f"{len(seen_wheres)}-{i}", title="Data Analyst") for i in range(3)]
        return ("3 postings", SearchResult(query=what, postings=postings, api_total=3))

    def _always_search(_msgs: Any) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"tc-{len(seen_wheres)}",
                    "name": "sparse_search",
                    "args": {"what": "Data Analyst", "country_code": "in", "where": "Bangalore"},
                }
            ],
        )

    graph = build_graph(
        llm=FakeS4LLM(_clear_norm(), _plan_draft(), _always_search),
        search_tool=sparse_search,
    )
    out = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore")},
        {"configurable": {"thread_id": "t18-broaden-2"}},
    )
    assert out["retry_count"] == 2
    assert len(out["search_attempts"]) == 3  # attempt 0, retry 1, retry 2
    assert out["plan"].where == "Karnataka"  # broaden retry 2 set broader_where
    assert out["plan"].max_days_old == 90


def test_t19_sufficient_on_retry_1_stops_broadening() -> None:
    """T-19: stops after retry 1 when relevant_postings reaches MIN_RELEVANT_POSTINGS (30)."""
    attempt_calls = 0

    @tool(response_format="content_and_artifact")
    def growing_search(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Growing fake tool."""
        nonlocal attempt_calls
        attempt_calls += 1
        count = 5 if attempt_calls == 1 else 30
        postings = [JobPosting(id=f"a{attempt_calls}-{i}", title=f"Data Analyst {i}") for i in range(count)]
        return (f"{count} postings", SearchResult(query=what, postings=postings, api_total=count))

    def _no_call(_msgs: Any) -> AIMessage:
        return AIMessage(content="no calls")  # triggers fallback_search on each attempt

    graph = build_graph(
        llm=FakeS4LLM(_clear_norm(), _plan_draft(), _no_call),
        search_tool=growing_search,
    )
    out = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore")},
        {"configurable": {"thread_id": "t19-retry-1"}},
    )
    assert out["retry_count"] == 1
    assert len(out["relevant_postings"]) >= 30
    assert len(out["search_attempts"]) == 2


def test_t39_fallback_search_and_all_searches_failed() -> None:
    """T-39 & T-22: model exception triggers fallback_search; if all searches error, sets failure."""
    @tool(response_format="content_and_artifact")
    def failing_search(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Failing fake tool."""
        return ("failed", SearchResult(query=what, error="timeout"))

    def _raising_llm(_msgs: Any) -> AIMessage:
        raise RuntimeError("model unavailable")

    graph = build_graph(
        llm=FakeS4LLM(_clear_norm(), _plan_draft(), _raising_llm),
        search_tool=failing_search,
    )
    out = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore")},
        {"configurable": {"thread_id": "t39-all-fail"}},
    )
    assert "All job searches failed" in out["failure"]
    assert out["raw_postings"] == []
    assert any("The model produced no search" in a for a in out["assumptions"])


def test_aud009_api_total_updates_from_zero_on_broaden() -> None:
    """AUD-009: api_total updates from 0 when a later healthy search returns >0 matches, and preserves first >0."""
    plan = SearchPlan(title_variants=["Data Analyst"], country_code="in", where="Bangalore")

    # 1. Attempt 0 returns 0 matches -> api_total == 0
    s1 = process_postings(
        {
            "plan": plan,
            "retry_count": 0,
            "fallback_results": [SearchResult(query="Mid Data Analyst", postings=[], api_total=0)],
        }
    )
    assert s1["api_total"] == 0

    # 2. Broaden retry returns 150 matches -> api_total updates from 0 to 150
    p1 = JobPosting(id="1", title="Data Analyst")
    s2 = process_postings(
        {
            "plan": plan,
            "retry_count": 1,
            "api_total": s1["api_total"],
            "raw_postings": s1["raw_postings"],
            "fallback_results": [SearchResult(query="Data Analyst", postings=[p1], api_total=150)],
        }
    )
    assert s2["api_total"] == 150

    # 3. Subsequent search returning 40 does not overwrite first positive 150
    s3 = process_postings(
        {
            "plan": plan,
            "retry_count": 2,
            "api_total": s2["api_total"],
            "raw_postings": s2["raw_postings"],
            "fallback_results": [SearchResult(query="BI Analyst", postings=[], api_total=40)],
        }
    )
    assert s3["api_total"] == 150


def test_mta007_dedupes_fallback_assumption_and_handles_empty_results_with_errors() -> None:
    """MTA-007: fallback_search dedupes repeated assumptions; empty results + prior errors sets failure while healthy empty succeeds."""
    from talent_scout.graph.nodes.fetch import fallback_search

    @tool(response_format="content_and_artifact")
    def empty_ok_search(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Return empty healthy SearchResult."""
        return ("0 found", SearchResult(query=what, postings=[], api_total=0))

    plan = SearchPlan(title_variants=["Data Analyst"], country_code="in", where="Bangalore")
    fb1 = fallback_search({"plan": plan, "assumptions": []}, search_tool=empty_ok_search)
    assert len(fb1["assumptions"]) == 1
    fb2 = fallback_search({"plan": plan, "assumptions": fb1["assumptions"]}, search_tool=empty_ok_search)
    assert fb2["assumptions"] == []

    # Healthy empty search result -> all_failed is False (no failure key)
    healthy_empty = process_postings(
        {
            "plan": plan,
            "retry_count": 0,
            "fallback_results": [SearchResult(query="Data Analyst", postings=[], api_total=0)],
        }
    )
    assert "failure" not in healthy_empty

    # Empty results list combined with prior search/model errors -> all_failed sets failure
    errored_empty = process_postings(
        {
            "plan": plan,
            "retry_count": 0,
            "errors": ["fetch_agent model error: timeout"],
        }
    )
    assert "All job searches failed" in errored_empty["failure"]


def test_final_audit_api_total_updates_from_small_positive_on_broaden() -> None:
    """api_total tracks the max healthy Adzuna count so narrow initial count (e.g. 1) updates on broaden."""
    plan = SearchPlan(title_variants=["Data Analyst"], country_code="in", where="Bangalore")
    s1 = process_postings(
        {
            "plan": plan,
            "retry_count": 0,
            "fallback_results": [SearchResult(query="Mid Data Analyst hybrid", postings=[], api_total=1)],
        }
    )
    assert s1["api_total"] == 1

    s2 = process_postings(
        {
            "plan": plan,
            "retry_count": 2,
            "api_total": s1["api_total"],
            "raw_postings": s1["raw_postings"],
            "fallback_results": [
                SearchResult(query="Data Analyst", postings=[JobPosting(id="1", title="Data Analyst")], api_total=198)
            ],
        }
    )
    assert s2["api_total"] == 198
