"""Offline integration tests for S6 brief generation, zero-results path, fallback, and CLI --out (T-23, T-25)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from cli import run_cli
from talent_scout.graph.builder import build_graph
from talent_scout.schemas import (
    BatchExtraction,
    BriefNarrative,
    ClarityAssessment,
    Confidence,
    HiringRequest,
    JobPosting,
    MarketBrief,
    NormalizedRequest,
    PlanDraft,
    PostingSkills,
    SearchResult,
)


class FakeS6LLM:
    """Fake LLM supporting all S1-S6 stages."""

    def __init__(self, *, fail_narrative: bool = False) -> None:
        self.narrative_calls = 0
        self._fail_narrative = fail_narrative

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
                lambda _m: PlanDraft(title_variants=["Data Analyst"], broader_titles=[], exclude_terms=[])
            )
        if schema is BatchExtraction:
            return RunnableLambda(
                lambda _m: BatchExtraction(items=[PostingSkills(posting_id="p-0", skills=["Python"])])
            )
        if schema is BriefNarrative:
            def _narr(_m: Any) -> BriefNarrative:
                self.narrative_calls += 1
                if self._fail_narrative:
                    raise RuntimeError("narrative model failed")
                return BriefNarrative(
                    summary="Found 30 relevant postings for Data Analyst in Bangalore.",
                    insights=[],
                    suggested_title="Data Analyst",
                )

            return RunnableLambda(_narr)
        raise KeyError(schema)

    def bind_tools(self, _tools: Any) -> RunnableLambda:
        return RunnableLambda(lambda _m: AIMessage(content="run fallback"))


def test_t23_zero_results_healthy_api_skips_narrative_llm() -> None:
    """T-23: zero results with healthy API produces Low-confidence brief and skips narrative LLM."""
    @tool(response_format="content_and_artifact")
    def empty_search(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Return empty healthy result."""
        return ("0 found", SearchResult(query=what, postings=[], api_total=0))

    llm = FakeS6LLM()
    graph = build_graph(llm=llm, search_tool=empty_search)
    out = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore")},
        {"configurable": {"thread_id": "t23-zero"}},
    )
    brief: MarketBrief = out["brief"]
    assert llm.narrative_calls == 0
    assert brief.status == "limited_data"
    assert brief.hiring_outlook.confidence is Confidence.LOW
    assert brief.recommendations.salary_band is None


def test_t25_narrative_llm_failure_uses_deterministic_templates() -> None:
    """T-25: narrative LLM failure falls back to deterministic fact templates."""
    @tool(response_format="content_and_artifact")
    def ok_search(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Return 30 postings."""
        postings = [
            JobPosting(id=f"p-{i}", title=f"Data Analyst {i}", description="Python")
            for i in range(30)
        ]
        return ("30 found", SearchResult(query=what, postings=postings, api_total=30))

    llm = FakeS6LLM(fail_narrative=True)
    graph = build_graph(llm=llm, search_tool=ok_search)
    out = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore")},
        {"configurable": {"thread_id": "t25-narr-fail"}},
    )
    assert llm.narrative_calls == 2  # retried once before falling back
    assert out["brief"].summary.startswith("Found 30 relevant postings")
    assert "## Summary" in out["brief_markdown"]


def test_cli_out_writes_four_files(tmp_path: Path) -> None:
    """S6 CLI `--out` writes brief.json, brief.md, request.json, and questions.json."""
    @tool(response_format="content_and_artifact")
    def ok_search(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Return 30 postings."""
        postings = [
            JobPosting(id=f"p-{i}", title=f"Data Analyst {i}", description="Python")
            for i in range(30)
        ]
        return ("30 found", SearchResult(query=what, postings=postings, api_total=30))

    out_dir = tmp_path / "sample_out"
    rc = run_cli(
        ["--role", "Data Analyst", "--location", "Bangalore", "--out", str(out_dir)],
        llm=FakeS6LLM(),
        search_tool=ok_search,
    )
    assert rc == 0
    for name in ("brief.json", "brief.md", "request.json", "questions.json"):
        assert (out_dir / name).exists()
    assert json.loads((out_dir / "questions.json").read_text(encoding="utf-8")) == []
    parsed_brief = MarketBrief.model_validate_json((out_dir / "brief.json").read_text(encoding="utf-8"))
    assert parsed_brief.metrics.demand.relevant_postings == 30
