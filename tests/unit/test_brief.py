"""Unit tests for outlook, number verification, brief assembly, and Markdown rendering (T-09, T-11, T-12, T-37, T-38)."""

from __future__ import annotations

from datetime import datetime, timezone

from langchain_core.runnables import RunnableLambda

from talent_scout.graph.nodes.write_brief import (
    build_facts,
    build_salary_band,
    verify_narrative_numbers,
    write_brief,
)
from talent_scout.schemas import (
    BriefNarrative,
    Confidence,
    DemandMetrics,
    EmployerCount,
    HiringRequest,
    InsightDraft,
    JobPosting,
    MarketBrief,
    MarketMetrics,
    NormalizedRequest,
    OutlookRating,
    SalaryMetrics,
    SkillMetrics,
    SkillStat,
)
from talent_scout.services.outlook import compute_hiring_outlook
from talent_scout.services.render import render_markdown


def _demand(relevant: int, employers: int, top_count: int = 2) -> DemandMetrics:
    top = [EmployerCount(name="TopCo", count=top_count, posting_ids=["1"])] if employers > 0 else []
    return DemandMetrics(
        collected=relevant,
        duplicates_removed=0,
        relevant_postings=relevant,
        unique_employers=employers,
        top_employers=top,
        posted_last_7_days=min(relevant, 5),
        posted_last_30_days=relevant,
    )


def test_t09_and_t37_hiring_outlook_rules() -> None:
    """T-09 & T-37: all outlook branches, default Competitive on thin/concentrated data, target<100 note."""
    # <10 postings -> Competitive, Low
    o1, _ = compute_hiring_outlook(_demand(8, 6))
    assert o1.rating is OutlookRating.COMPETITIVE
    assert o1.confidence is Confidence.LOW
    assert "Too little evidence" in o1.reason

    # <5 employers -> Competitive, Low
    o2, _ = compute_hiring_outlook(_demand(40, 4))
    assert o2.rating is OutlookRating.COMPETITIVE
    assert o2.confidence is Confidence.LOW

    # top_share > 0.5 -> Competitive, Low
    o3, _ = compute_hiring_outlook(_demand(20, 6, top_count=11))
    assert o3.rating is OutlookRating.COMPETITIVE
    assert o3.confidence is Confidence.LOW

    # >=100 postings and >=40 employers -> Hard to fill, capped at Medium
    o4, notes4 = compute_hiring_outlook(_demand(120, 45), target_postings=150)
    assert o4.rating is OutlookRating.HARD
    assert o4.confidence is Confidence.MEDIUM
    assert notes4 == []

    # >=15 employers -> Competitive
    o5, notes5 = compute_hiring_outlook(_demand(40, 18), target_postings=60)
    assert o5.rating is OutlookRating.COMPETITIVE
    assert any("target_postings < 100" in n for n in notes5)

    # Otherwise -> Favourable
    o6, _ = compute_hiring_outlook(_demand(35, 10))
    assert o6.rating is OutlookRating.FAVOURABLE
    assert o6.confidence is Confidence.MEDIUM


def test_t11_number_verification_and_fallback_and_salary_band() -> None:
    """T-11: invented numbers rejected; write_brief retries and falls back to templates; salary band rounded."""
    metrics = MarketMetrics(
        demand=_demand(40, 18),
        salary=SalaryMetrics(
            currency="USD",
            disclosed_count=10,
            usable_count=6,
            disclosure_rate=0.25,
            predicted_excluded=0,
            ambiguous_period_excluded=4,
            implausible_excluded=0,
            p25=95400.0,
            median=112300.0,
            p75=138700.0,
            sufficient=True,
            posting_ids=["1", "2", "3", "4", "5", "6"],
        ),
        skills=SkillMetrics(
            skills=[SkillStat(name="SQL", count=30, share=0.75, posting_ids=["1"])],
            postings_analysed=40,
            postings_with_skills=32,
            coverage=0.80,
        ),
    )
    facts = build_facts(metrics, "Data Analyst", "Austin")
    bad_narrative = BriefNarrative(
        summary="There are 999 postings with 50% growth.",  # 999 and 50 are invented!
        insights=[InsightDraft(metric_id="demand.volume", statement="40 postings found.")],
        suggested_title="Data Analyst",
    )
    bad_nums = verify_narrative_numbers(bad_narrative, facts)
    assert "999" in bad_nums
    assert "50" in bad_nums

    band, note = build_salary_band(metrics, OutlookRating.COMPETITIVE)
    assert note is None
    assert band is not None
    assert band.low == 95400.0
    assert band.high == 139000.0  # 138700 rounded to 3 sig figs

    class _BadLLM:
        def with_structured_output(self, _schema: type) -> RunnableLambda:
            return RunnableLambda(lambda _m: bad_narrative)

    res = write_brief(
        {
            "request": HiringRequest(role="Data Analyst", location="Austin"),
            "normalized": NormalizedRequest(
                role_title="Data Analyst",
                city="Austin",
                country_code="us",
                location_label="Austin, TX",
            ),
            "relevant_postings": [JobPosting(id="1", title="Data Analyst", redirect_url="https://example.com/1")],
            "metrics": metrics,
        },
        llm=_BadLLM(),
    )
    brief: MarketBrief = res["brief"]
    assert "999" not in brief.summary
    assert any("unverified numbers" in lim for lim in brief.run_notes.limitations)


def test_t12_and_t38_markdown_sections_and_missing_data_brief() -> None:
    """T-12 & T-38: Markdown has all §7 sections, strips unsafe URLs, and handles zero salary/employers/skills."""
    metrics = MarketMetrics(
        demand=_demand(5, 0, top_count=0),
        salary=SalaryMetrics(
            currency="INR",
            disclosed_count=0,
            usable_count=0,
            disclosure_rate=0.0,
            predicted_excluded=0,
            ambiguous_period_excluded=0,
            implausible_excluded=0,
            sufficient=False,
        ),
        skills=SkillMetrics(
            skills=[],
            postings_analysed=5,
            postings_with_skills=0,
            coverage=0.0,
        ),
    )

    class _ValidLLM:
        def with_structured_output(self, _schema: type) -> RunnableLambda:
            return RunnableLambda(
                lambda _m: BriefNarrative(
                    summary="Found 5 relevant postings in Bangalore. Pay and skill data are limited.",
                    insights=[InsightDraft(metric_id="demand.volume", statement="5 postings found.")],
                    suggested_title="Data Analyst",
                )
            )

    res = write_brief(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "normalized": NormalizedRequest(
                role_title="Data Analyst",
                city="Bangalore",
                country_code="in",
                location_label="Bangalore, India",
            ),
            "relevant_postings": [
                JobPosting(id="1", title="Data Analyst", redirect_url="javascript:alert(1)"),
                JobPosting(id="2", title="Data Analyst", redirect_url="https://adzuna.in/jobs/2"),
            ],
            "metrics": metrics,
        },
        llm=_ValidLLM(),
    )
    brief: MarketBrief = res["brief"]
    md: str = res["brief_markdown"]

    assert brief.status == "limited_data"
    assert brief.hiring_outlook.confidence is Confidence.LOW
    assert brief.recommendations.salary_band is None
    assert "at least 5 are needed" in (brief.recommendations.salary_note or "")

    # JSON round-trip
    restored = MarketBrief.model_validate_json(brief.model_dump_json())
    assert restored.role == "Data Analyst"

    # §7 sections present
    for heading in (
        "# Talent Market Brief:",
        "## Hiring outlook:",
        "## Summary",
        "## Key numbers",
        "## Insights",
        "## Recommendations",
        "## Top skills",
        "## Top employers",
        "## Run notes",
        "## Evidence",
        "Data: The Adzuna API",
    ):
        assert heading in md
    assert "javascript:" not in md
    assert "https://adzuna.in/jobs/2" in md


def test_aud011_skills_fact_supporting_postings_matches_confidence_and_ids() -> None:
    """AUD-011: skills.top supporting_postings equals top_sk.count, len(posting_ids), and n in confidence_reason."""
    metrics = MarketMetrics(
        demand=_demand(40, 18),
        salary=SalaryMetrics(
            currency="INR",
            disclosed_count=0,
            usable_count=0,
            disclosure_rate=0.0,
            predicted_excluded=0,
            ambiguous_period_excluded=0,
            implausible_excluded=0,
            sufficient=False,
        ),
        skills=SkillMetrics(
            skills=[
                SkillStat(name="SQL", count=5, share=0.125, posting_ids=["1", "2", "3", "4", "5"]),
                SkillStat(name="Python", count=3, share=0.075, posting_ids=["6", "7", "8"]),
            ],
            postings_analysed=40,
            postings_with_skills=15,
            coverage=15 / 40,
        ),
    )
    facts = {f.metric_id: f for f in build_facts(metrics, "Data Analyst", "Bangalore")}
    sk_fact = facts["skills.top"]
    assert sk_fact.supporting_postings == 5
    assert len(sk_fact.posting_ids) == 5
    assert "n=5" in sk_fact.confidence_reason

    # Zero-skills boundary
    empty_metrics = metrics.model_copy(
        update={
            "skills": SkillMetrics(
                skills=[],
                postings_analysed=40,
                postings_with_skills=0,
                coverage=0.0,
            )
        }
    )
    empty_fact = {f.metric_id: f for f in build_facts(empty_metrics, "Data Analyst", "Bangalore")}["skills.top"]
    assert empty_fact.supporting_postings == 0
    assert empty_fact.posting_ids == []
    assert "n=0" in empty_fact.confidence_reason


def test_mta006_status_evidence_ids_and_normalized_candidate_titles() -> None:
    """MTA-006: recovered fetch error keeps complete status, demand.volume includes non-top-10 IDs, and titles normalize."""
    from talent_scout.graph.nodes.write_brief import _candidate_titles
    from talent_scout.schemas.search import SearchAttempt

    # 1. Normalized candidate titles merge casing/whitespace/punctuation variants without merging distinct roles
    postings = [
        JobPosting(id=f"p-{i}", title=title, company=f"Employer {i}")
        for i, title in enumerate(
            [
                "Data Analyst",
                "data analyst",
                "  Data   Analyst! ",
                "Senior Data Analyst",
                "BI Analyst",
            ],
            start=1,
        )
    ]
    titles = _candidate_titles(postings, "data analyst")
    assert titles[0] == "Data Analyst"
    assert len([t for t in titles if t.lower() == "data analyst"]) == 1
    assert "Senior Data Analyst" in titles
    assert "BI Analyst" in titles

    # 2. demand.volume includes non-top-10 employer posting IDs & recovered fetch_agent error keeps status="complete"
    extra_postings = [JobPosting(id=f"e-{i}", title="Data Analyst", company=f"SmallCo {i}") for i in range(40)]
    metrics = MarketMetrics(
        demand=_demand(40, 40),
        salary=SalaryMetrics(
            currency="INR",
            disclosed_count=0,
            usable_count=0,
            disclosure_rate=0.0,
            predicted_excluded=0,
            ambiguous_period_excluded=0,
            implausible_excluded=0,
            sufficient=False,
        ),
        skills=SkillMetrics(skills=[], postings_analysed=40, postings_with_skills=0, coverage=0.0),
    )

    class _LLM:
        def with_structured_output(self, _schema: type) -> RunnableLambda:
            return RunnableLambda(
                lambda _m: BriefNarrative(
                    summary="Found 40 relevant postings in Bangalore across 40 named employers.",
                    insights=[InsightDraft(metric_id="demand.volume", statement="Found 40 relevant postings.")],
                    suggested_title="Data Analyst",
                )
            )

    res = write_brief(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "normalized": NormalizedRequest(
                role_title="Data Analyst",
                city="Bangalore",
                country_code="in",
                location_label="Bangalore, India",
            ),
            "relevant_postings": extra_postings,
            "metrics": metrics,
            "errors": ["fetch_agent model error: transient timeout"],
            "search_attempts": [
                SearchAttempt(
                    attempt=1,
                    queries=["Data Analyst"],
                    change="initial search",
                    cumulative_relevant=40,
                )
            ],
        },
        llm=_LLM(),
    )
    brief: MarketBrief = res["brief"]
    assert brief.status == "complete"
    assert "fetch_agent model error: transient timeout" in brief.run_notes.errors
    vol_insight = next(ins for ins in brief.insights if ins.metric_id == "demand.volume")
    assert vol_insight.supporting_postings == 40
    assert len(vol_insight.evidence_posting_ids) == 40
    assert "e-39" in vol_insight.evidence_posting_ids
