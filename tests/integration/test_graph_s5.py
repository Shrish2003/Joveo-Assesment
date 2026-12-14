"""Offline integration tests for S5 Send fan-out, 450 postings, and batch failures (T-20, T-21)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from talent_scout.graph.builder import build_graph
from talent_scout.schemas import (
    BatchExtraction,
    BriefNarrative,
    ClarityAssessment,
    HiringRequest,
    JobPosting,
    NormalizedRequest,
    PlanDraft,
    PostingSkills,
    SearchResult,
)


class FakeS5LLM:
    """Fake LLM supporting clarity, planning, tool calling, and batch skill extraction."""

    def __init__(self, fail_batch_indices: set[int] | None = None) -> None:
        self._fail_batches = fail_batch_indices or set()
        self._batch_call = 0

    def with_structured_output(self, schema: type) -> RunnableLambda:
        if schema is ClarityAssessment:
            return RunnableLambda(
                lambda _m: ClarityAssessment(
                    is_clear=True,
                    normalized=NormalizedRequest(
                        role_title="Data Analyst",
                        city="Bangalore",
                        country_code="in",
                        location_label="Bangalore, India",
                    ),
                )
            )
        if schema is PlanDraft:
            return RunnableLambda(
                lambda _m: PlanDraft(
                    title_variants=["Data Analyst"],
                    broader_titles=[],
                    exclude_terms=[],
                )
            )
        if schema is BatchExtraction:
            def _extract(messages: Any) -> BatchExtraction:
                idx = self._batch_call
                self._batch_call += 1
                if idx in self._fail_batches:
                    raise RuntimeError("simulated batch failure")
                # Parse posting IDs from <ads> JSON in HumanMessage
                text = messages[1].content
                ads_json = text.split("<ads>\n", 1)[1].rsplit("\n</ads>", 1)[0]
                ads = json.loads(ads_json)
                return BatchExtraction(
                    items=[
                        PostingSkills(posting_id=ad["id"], skills=["Python", "SQL"])
                        for ad in ads
                    ]
                )

            return RunnableLambda(_extract)
        if schema is BriefNarrative:
            return RunnableLambda(
                lambda _m: BriefNarrative(summary="Market brief summary.", insights=[], suggested_title="Data Analyst")
            )
        raise KeyError(schema)

    def bind_tools(self, _tools: Any) -> RunnableLambda:
        return RunnableLambda(lambda _m: AIMessage(content="run fallback"))


def test_t20_450_postings_9_batches_via_send() -> None:
    """T-20: 450 postings split into 9 batches of 50 via Send and merged cleanly."""
    @tool(response_format="content_and_artifact")
    def search_450(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Return 450 postings."""
        postings = [
            JobPosting(
                id=f"p-{i}",
                title=f"Data Analyst {i}",
                company=f"Company {i % 20}",
                description="Looking for Python and SQL.",
            )
            for i in range(450)
        ]
        return ("450 found", SearchResult(query=what, postings=postings, api_total=450))

    graph = build_graph(llm=FakeS5LLM(), search_tool=search_450)
    out = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore", target_postings=450)},
        {"configurable": {"thread_id": "t20-450"}},
    )
    metrics = out["metrics"]
    assert metrics.demand.relevant_postings == 450
    assert len(out["extractions"]) == 450
    assert metrics.skills.postings_analysed == 450
    assert metrics.skills.postings_with_skills == 450
    assert metrics.skills.failed_batches == 0
    by_skill = {s.name: s for s in metrics.skills.skills}
    assert by_skill["Python"].count == 450
    assert by_skill["SQL"].count == 450


def test_t21_one_batch_fails_recorded_without_crashing() -> None:
    """T-21: one extraction batch fails -> recorded in batch_errors and SkillMetrics.failed_batches."""
    @tool(response_format="content_and_artifact")
    def search_100(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Return 100 postings (2 batches of 50)."""
        postings = [
            JobPosting(
                id=f"p-{i}",
                title=f"Data Analyst {i}",
                description="Python and SQL required.",
            )
            for i in range(100)
        ]
        return ("100 found", SearchResult(query=what, postings=postings, api_total=100))

    graph = build_graph(llm=FakeS5LLM(fail_batch_indices={1}), search_tool=search_100)
    out = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore", target_postings=100)},
        {"configurable": {"thread_id": "t21-batch-fail"}},
    )
    assert len(out["batch_errors"]) == 1
    assert out["metrics"].skills.failed_batches == 1
    assert out["metrics"].skills.postings_analysed == 100
    assert out["metrics"].skills.postings_with_skills == 50


def test_mta005_build_run_config_enforces_max_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    """MTA-005: build_run_config sets max_concurrency=MAX_CONCURRENCY and caps Send concurrency at 3."""
    import threading
    import time
    from talent_scout.config import MAX_CONCURRENCY, build_run_config
    from talent_scout.graph.nodes import analyse as analyse_node

    cfg = build_run_config("mta005-thread")
    assert cfg["max_concurrency"] == MAX_CONCURRENCY == 3
    assert cfg["configurable"] == {"thread_id": "mta005-thread"}

    lock = threading.Lock()
    active = 0
    peak = 0
    orig_extract = analyse_node.extract_batch

    def tracked_extract(state: Any, *, llm: Any = None) -> dict[str, Any]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.02)
            return orig_extract(state, llm=llm)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr("talent_scout.graph.builder.extract_batch", tracked_extract)

    @tool(response_format="content_and_artifact")
    def search_450(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Return 450 postings."""
        postings = [
            JobPosting(
                id=f"c-{i}",
                title=f"Data Analyst {i}",
                company=f"Company {i % 10}",
                description="Looking for Python and SQL.",
            )
            for i in range(450)
        ]
        return ("450 found", SearchResult(query=what, postings=postings, api_total=450))

    graph = build_graph(llm=FakeS5LLM(), search_tool=search_450)
    out = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore", target_postings=450)},
        cfg,
    )
    assert out["metrics"].demand.relevant_postings == 450
    assert 1 <= peak <= MAX_CONCURRENCY
