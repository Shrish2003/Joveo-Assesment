"""Offline integration tests for S3 graph skeleton, checkpointing, and clarification (T-08, T-13, T-14, T-15)."""

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.types import Command

from talent_scout.graph.builder import build_checkpointer, build_graph
from talent_scout.graph.nodes.clarify import _fallback_normalized
from talent_scout.graph.routing import route_clarity
from talent_scout.schemas import (
    QA,
    BatchExtraction,
    BriefNarrative,
    ClarificationQuestion,
    ClarityAssessment,
    Confidence,
    DemandMetrics,
    EmployerCount,
    EvidencePosting,
    FxInfo,
    HiringOutlook,
    HiringRequest,
    Insight,
    JobPosting,
    MarketBrief,
    MarketMetrics,
    NormalizedRequest,
    OutlookRating,
    PlanDraft,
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


@tool(response_format="content_and_artifact")
def _offline_search_tool(
    what: str,
    country_code: str,
    where: str = "",
    distance_km: int = 25,
    max_days_old: int = 30,
    pages: int = 1,
) -> tuple[str, SearchResult]:
    """Offline stub search tool for S3 tests."""
    postings = [JobPosting(id=f"s3-{i}", title=f"{what} {i}") for i in range(30)]
    return ("ok", SearchResult(query=what, postings=postings, api_total=30))


class FakeStructuredLLM:
    """Deterministic fake LLM supporting `with_structured_output(schema)` and `bind_tools`."""

    def __init__(self, handlers: dict[type, Any]) -> None:
        self._handlers = handlers
        self.calls: list[type] = []

    def with_structured_output(self, schema: type) -> RunnableLambda:
        def _invoke(messages: Any) -> Any:
            self.calls.append(schema)
            if schema is BatchExtraction and BatchExtraction not in self._handlers:
                return BatchExtraction(items=[])
            if schema is BriefNarrative and BriefNarrative not in self._handlers:
                return BriefNarrative(summary="Market brief summary.", insights=[], suggested_title="Data Analyst")
            handler = self._handlers[schema]
            return handler(messages) if callable(handler) else handler

        return RunnableLambda(_invoke)

    def bind_tools(self, _tools: Any) -> RunnableLambda:
        return RunnableLambda(lambda _m: AIMessage(content="ok"))


def test_t08_checkpoint_roundtrip_and_mermaid() -> None:
    """T-08: ScoutState restores Pydantic types with zero unregistered-type warnings."""
    checkpointer = build_checkpointer()
    graph = build_graph(
        llm=FakeStructuredLLM(
            {
                ClarityAssessment: ClarityAssessment(
                    is_clear=True,
                    normalized=NormalizedRequest(
                        role_title="Data Analyst",
                        city="Bangalore",
                        country_code="in",
                        location_label="Bangalore, India",
                    ),
                ),
                PlanDraft: PlanDraft(
                    title_variants=["Data Analyst", "BI Analyst"],
                    broader_titles=["Business Analyst"],
                    exclude_terms=["intern"],
                    broader_where="Karnataka",
                ),
            }
        ),
        search_tool=_offline_search_tool,
        checkpointer=checkpointer,
    )

    mermaid = graph.get_graph().draw_mermaid()
    assert "assess_request" in mermaid
    assert "ask_clarification" in mermaid
    assert "plan_search" in mermaid
    assert "review_plan" in mermaid

    cfg = {"configurable": {"thread_id": "t08-roundtrip"}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph.invoke({"request": HiringRequest(role="Data Analyst", location="Bangalore")}, cfg)
        snap = graph.get_state(cfg)

    unregistered = [w for w in caught if "unregistered" in str(w.message).lower()]
    assert unregistered == []
    assert isinstance(snap.values["request"], HiringRequest)
    assert isinstance(snap.values["normalized"], NormalizedRequest)
    assert isinstance(snap.values["plan"], SearchPlan)

    # Also verify serde round-trip on nested MarketMetrics & MarketBrief
    serde = checkpointer.serde
    brief = MarketBrief(
        generated_at=datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc),
        status="complete",
        role="Data Analyst",
        location="Bangalore",
        summary="Summary.",
        insights=[
            Insight(
                metric_id="demand.volume",
                category="demand",
                statement="40 postings.",
                confidence=Confidence.MEDIUM,
                confidence_reason="20 <= n < 50",
                supporting_postings=40,
                evidence_posting_ids=["1"],
            )
        ],
        recommendations=Recommendations(
            job_title="Data Analyst",
            salary_band=SalaryBand(low=800000, high=1200000, currency="INR", basis="P25-P75"),
            top_skills=["SQL"],
        ),
        hiring_outlook=HiringOutlook(
            rating=OutlookRating.COMPETITIVE,
            reason="18 employers.",
            confidence=Confidence.MEDIUM,
        ),
        metrics=MarketMetrics(
            demand=DemandMetrics(
                collected=40,
                duplicates_removed=0,
                relevant_postings=40,
                unique_employers=18,
                top_employers=[EmployerCount(name="Acme", count=2, posting_ids=["1", "2"])],
                posted_last_7_days=10,
                posted_last_30_days=40,
            ),
            salary=SalaryMetrics(
                currency="INR",
                disclosed_count=5,
                usable_count=5,
                disclosure_rate=0.125,
                predicted_excluded=0,
                ambiguous_period_excluded=0,
                implausible_excluded=0,
                sufficient=True,
                fx=FxInfo(source_currency="INR", rate=1.0, date="2026-12-13"),
                posting_ids=["1"],
            ),
            skills=SkillMetrics(
                skills=[SkillStat(name="SQL", count=20, share=0.5, posting_ids=["1"])],
                postings_analysed=40,
                postings_with_skills=30,
                coverage=0.75,
            ),
        ),
        evidence=[
            EvidencePosting(
                id="1",
                title="Data Analyst",
                company="Acme",
                location="Bangalore",
                url="https://example.com/1",
                created=None,
            )
        ],
        run_notes=RunNotes(
            questions_and_answers=[QA(round=1, question="q", answer="a")],
            postings_analysed=40,
            assumptions=[],
            search_attempts=[SearchAttempt(attempt=0, queries=["Data Analyst"], change="init", cumulative_relevant=40)],
            limitations=[],
            errors=[],
            models=["gemini-3.5-flash-lite"],
        ),
    )
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        encoded = serde.dumps_typed({"brief": brief, "posting": JobPosting(id="1", title="DA")})
        decoded = serde.loads_typed(encoded)
    assert [w for w in caught2 if "unregistered" in str(w.message).lower()] == []
    assert isinstance(decoded["brief"], MarketBrief)
    assert isinstance(decoded["posting"], JobPosting)


def test_t13_clear_request_no_interrupt_and_plan_modifiers() -> None:
    """T-13: clear request skips interrupt and generates SearchPlan with seniority/work_mode."""
    llm = FakeStructuredLLM(
        {
            ClarityAssessment: ClarityAssessment(
                is_clear=True,
                normalized=NormalizedRequest(
                    role_title="Data Analyst",
                    city="Bangalore",
                    country_code="IN",
                    location_label="Bangalore, India",
                    seniority=Seniority.SENIOR,
                    work_mode=WorkMode.HYBRID,
                ),
            ),
            PlanDraft: PlanDraft(
                title_variants=["Data Analyst", "Business Intelligence Analyst"],
                broader_titles=["Business Analyst"],
                exclude_terms=["intern"],
                broader_where="Karnataka",
            ),
        }
    )
    graph = build_graph(llm=llm, search_tool=_offline_search_tool)
    cfg = {"configurable": {"thread_id": "t13-clear"}}
    out = graph.invoke(
        {
            "request": HiringRequest(
                role="Data Analyst",
                location="Bangalore",
                seniority=Seniority.SENIOR,
                work_mode=WorkMode.HYBRID,
                target_postings=100,
            ),
            "review_plan": False,
        },
        cfg,
    )
    assert "__interrupt__" not in out
    assert out["plan"].country_code == "in"
    assert out["plan"].where == "Bangalore"
    assert out["plan"].target_postings == 100
    assert out["plan"].title_variants[0] == "Senior Data Analyst hybrid"
    assert out["plan"].title_variants[1] == "Business Intelligence Analyst hybrid"


def test_t14_ambiguous_request_interrupt_and_resume() -> None:
    """T-14: ambiguous request interrupts, resumes on same thread, records qa_log, no repeat clarity call in ask_clarification."""
    clarity_calls = 0

    def _clarity(_messages: Any) -> ClarityAssessment:
        nonlocal clarity_calls
        clarity_calls += 1
        if clarity_calls == 1:
            return ClarityAssessment(
                is_clear=False,
                questions=[
                    ClarificationQuestion(
                        id="q1",
                        field="role",
                        question="Which kind of engineer?",
                        options=["Software", "Civil"],
                    ),
                    ClarificationQuestion(
                        id="q2",
                        field="location",
                        question="Which city in Texas?",
                        options=["Austin", "Dallas"],
                    ),
                ],
            )
        return ClarityAssessment(
            is_clear=True,
            normalized=NormalizedRequest(
                role_title="Software Engineer",
                city="Austin",
                region="Texas",
                country_code="us",
                location_label="Austin, Texas",
            ),
        )

    llm = FakeStructuredLLM(
        {
            ClarityAssessment: _clarity,
            PlanDraft: PlanDraft(
                title_variants=["Software Engineer"],
                broader_titles=["Backend Engineer"],
                exclude_terms=["intern"],
                broader_where="Texas",
            ),
        }
    )
    graph = build_graph(llm=llm, search_tool=_offline_search_tool)
    cfg = {"configurable": {"thread_id": "t14-ambiguous"}}

    paused = graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Texas")},
        cfg,
    )
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["type"] == "clarification"
    assert payload["round"] == 1
    assert len(payload["questions"]) == 2
    assert clarity_calls == 1

    resumed = graph.invoke(
        Command(resume={"answers": {"q1": "Software", "q2": "Austin", "q_unknown": "ignored"}}),
        cfg,
    )
    assert "__interrupt__" not in resumed
    assert clarity_calls == 2  # once before pause, once after ask_clarification -> assess_request
    assert len(resumed["qa_log"]) == 2
    assert resumed["qa_log"][0].answer == "Software"
    assert resumed["qa_log"][1].answer == "Austin"
    assert resumed["plan"].where == "Austin"


def test_t15_vague_answer_twice_caps_at_round_2() -> None:
    """T-15: stops asking after round 2 and proceeds with assumptions."""
    llm = FakeStructuredLLM(
        {
            ClarityAssessment: ClarityAssessment(
                is_clear=False,
                questions=[
                    ClarificationQuestion(
                        id="q1",
                        field="role",
                        question="Which role?",
                        options=["Software", "Data"],
                    )
                ],
                assumptions=["Interpreted vague input conservatively."],
            ),
            PlanDraft: PlanDraft(title_variants=["Engineer"], broader_titles=[], exclude_terms=[]),
        }
    )
    graph = build_graph(llm=llm, search_tool=_offline_search_tool)
    cfg = {"configurable": {"thread_id": "t15-vague"}}

    p1 = graph.invoke({"request": HiringRequest(role="Engineer", location="Austin")}, cfg)
    assert p1["__interrupt__"][0].value["round"] == 1

    p2 = graph.invoke(Command(resume={"answers": {"q1": ""}}), cfg)
    assert p2["__interrupt__"][0].value["round"] == 2
    assert p2["qa_log"][-1].answer == "(no answer)"

    done = graph.invoke(Command(resume={"answers": {"q1": "not sure"}}), cfg)
    assert "__interrupt__" not in done
    assert done["clarification_round"] == 2
    assert done["normalized"].role_title == "Engineer"
    assert any("2 clarification rounds" in a for a in done["assumptions"])


def test_aud008_fallback_normalized_which_city_vague_and_countries() -> None:
    """AUD-008: ignore vague answers, match location before 'which', and infer supported country codes."""
    req = HiringRequest(role="Engineer", location="Texas")
    qa = [
        QA(round=1, question="Which city in Texas?", answer="Austin"),
        QA(round=2, question="Which kind of engineer?", answer="any"),
    ]
    norm = _fallback_normalized(req, qa)
    assert norm is not None
    assert norm.role_title == "Engineer"
    assert norm.city == "Austin"
    assert norm.location_label == "Austin"
    assert norm.country_code == "us"

    for loc, expected_code in [
        ("Berlin, Germany", "de"),
        ("Toronto, Canada", "ca"),
        ("Sydney, Australia", "au"),
        ("Singapore", "sg"),
        ("Bangalore, India", "in"),
        ("London, UK", "gb"),
    ]:
        n = _fallback_normalized(HiringRequest(role="Data Analyst", location=loc), [])
        assert n is not None
        assert n.country_code == expected_code


def test_unsupported_country_and_llm_fallbacks_and_routing() -> None:
    """Unsupported country fails clearly; planning LLM error falls back; plan review edit works."""
    assert route_clarity({"failure": "bad"}) == "__end__"
    assert route_clarity({"pending_questions": [ClarificationQuestion(id="q1", field="role", question="?")]}) == "ask_clarification"
    assert route_clarity({}) == "plan_search"

    # Unsupported country
    bad_country_llm = FakeStructuredLLM(
        {
            ClarityAssessment: ClarityAssessment(
                is_clear=True,
                normalized=NormalizedRequest(
                    role_title="Data Analyst",
                    city="Tokyo",
                    country_code="jp",
                    location_label="Tokyo, Japan",
                ),
            ),
        }
    )
    res_bad = build_graph(llm=bad_country_llm, search_tool=_offline_search_tool).invoke(
        {"request": HiringRequest(role="Data Analyst", location="Tokyo")},
        {"configurable": {"thread_id": "bad-country"}},
    )
    assert "Unsupported country" in res_bad["failure"]

    # Planning LLM raises -> fallback single-title plan + plan review edit
    def _raise_plan(_messages: Any) -> PlanDraft:
        raise RuntimeError("transient LLM error")

    plan_err_llm = FakeStructuredLLM(
        {
            ClarityAssessment: ClarityAssessment(
                is_clear=True,
                normalized=NormalizedRequest(
                    role_title="Data Analyst",
                    city="Bangalore",
                    country_code="in",
                    location_label="Bangalore, India",
                ),
            ),
            PlanDraft: _raise_plan,
        }
    )
    cfg_rev = {"configurable": {"thread_id": "plan-review-edit"}}
    g_rev = build_graph(llm=plan_err_llm, search_tool=_offline_search_tool)
    paused = g_rev.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore"), "review_plan": True},
        cfg_rev,
    )
    assert paused["__interrupt__"][0].value["type"] == "plan_review"
    edited_plan = SearchPlan(
        title_variants=["Analytics Engineer"],
        country_code="in",
        where="Bangalore",
    )
    resumed = g_rev.invoke(
        Command(resume={"action": "edit", "plan": edited_plan.model_dump()}),
        cfg_rev,
    )
    assert resumed["plan"].title_variants == ["Analytics Engineer"]


def test_mta007_blank_role_and_location_skips_llm_and_fails_cleanly() -> None:
    """MTA-007: blank role and location fails cleanly without calling Gemini or entering planning."""
    class _ForbiddenLLM:
        def with_structured_output(self, _schema: type) -> RunnableLambda:
            def _boom(_m: Any) -> Any:
                raise AssertionError("LLM must not be called when both role and location are blank")

            return RunnableLambda(_boom)

        def bind_tools(self, _tools: Any) -> RunnableLambda:
            return RunnableLambda(lambda _m: AIMessage(content=""))

    g = build_graph(llm=_ForbiddenLLM(), search_tool=_offline_search_tool)
    out = g.invoke(
        {"request": HiringRequest(role="   ", location="")},
        {"configurable": {"thread_id": "mta007-blank"}},
    )
    assert "role or location" in out["failure"]
    assert "normalized" not in out
    assert "plan" not in out
