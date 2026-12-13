"""Unit tests for S1 schemas and ScoutState (including T-01)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import get_type_hints

import pytest
from pydantic import ValidationError

from talent_scout.graph.state import ScoutState
from talent_scout.schemas import (
    QA,
    SUPPORTED_COUNTRIES,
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


def test_t01_hiring_request_trims_whitespace_and_defaults() -> None:
    """T-01: whitespace trimmed; defaults applied; valid currency & target accepted."""
    req = HiringRequest(
        role="  Senior   Data   Analyst  ",
        location="  Bangalore,   India ",
        currency="INR",
        target_postings=150,
    )
    assert req.role == "Senior Data Analyst"
    assert req.location == "Bangalore, India"
    assert req.seniority is Seniority.ANY
    assert req.work_mode is WorkMode.ANY
    assert req.currency == "INR"
    assert req.target_postings == 150

    blank = HiringRequest()
    assert blank.role == ""
    assert blank.location == ""
    assert blank.details is None
    assert blank.currency is None


@pytest.mark.parametrize("bad_currency", ["usd", "US", "USDD", "123", ""])
def test_t01_hiring_request_rejects_bad_currency(bad_currency: str) -> None:
    """T-01: bad currency codes are rejected."""
    with pytest.raises(ValidationError):
        HiringRequest(role="Data Analyst", location="Austin", currency=bad_currency)


@pytest.mark.parametrize("bad_target", [0, 29, 501, -10])
def test_t01_hiring_request_rejects_out_of_range_target(bad_target: int) -> None:
    """T-01: out-of-range target_postings rejected."""
    with pytest.raises(ValidationError):
        HiringRequest(role="Data Analyst", location="Austin", target_postings=bad_target)


def test_t01_hiring_request_enforces_length_limits() -> None:
    """T-01: max_length constraints on role, location, and details."""
    with pytest.raises(ValidationError):
        HiringRequest(role="a" * 121)
    with pytest.raises(ValidationError):
        HiringRequest(location="b" * 121)
    with pytest.raises(ValidationError):
        HiringRequest(details="c" * 1001)


def test_clarity_assessment_consistency() -> None:
    """ClarityAssessment enforces clear vs unclear invariants."""
    norm = NormalizedRequest(
        role_title="Data Analyst",
        city="Bangalore",
        country_code="in",
        location_label="Bangalore, India",
    )
    clear = ClarityAssessment(is_clear=True, normalized=norm)
    assert clear.normalized == norm
    assert "in" in SUPPORTED_COUNTRIES

    q = ClarificationQuestion(
        id="q1",
        field="role",
        question="Which kind of engineer?",
        options=["Software", "Civil"],
    )
    unclear = ClarityAssessment(is_clear=False, questions=[q])
    assert len(unclear.questions) == 1

    with pytest.raises(ValidationError):
        ClarityAssessment(is_clear=True, normalized=None)
    with pytest.raises(ValidationError):
        ClarityAssessment(is_clear=True, normalized=norm, questions=[q])
    with pytest.raises(ValidationError):
        ClarityAssessment(is_clear=False, questions=[])


def test_clarification_request_response_and_qa() -> None:
    """ClarificationRequest, ClarificationResponse, and QA validate cleanly."""
    q = ClarificationQuestion(id="q1", field="location", question="Which city?")
    creq = ClarificationRequest(round=1, questions=[q])
    assert creq.type == "clarification"
    assert creq.model_dump()["type"] == "clarification"

    with pytest.raises(ValidationError):
        ClarificationRequest(round=1, questions=[])

    cresp = ClarificationResponse(answers={"q1": "Austin"})
    assert cresp.answers["q1"] == "Austin"

    qa = QA(round=1, question="Which city?", answer="Austin")
    assert qa.round == 1


def test_search_plan_and_review_models() -> None:
    """PlanDraft, SearchPlan, PlanReview*, and SearchAttempt validate."""
    draft = PlanDraft(
        title_variants=["Data Analyst", "BI Analyst"],
        broader_titles=["Business Analyst"],
        exclude_terms=["intern"],
        broader_where="Karnataka",
    )
    assert len(draft.title_variants) == 2

    plan = SearchPlan(
        title_variants=draft.title_variants,
        broader_titles=draft.broader_titles,
        exclude_terms=draft.exclude_terms,
        country_code="in",
        where="Bangalore",
        broader_where=draft.broader_where,
    )
    assert plan.distance_km == 25
    assert plan.max_days_old == 30
    assert plan.target_postings == 150

    rev_req = PlanReviewRequest(plan=plan)
    assert rev_req.type == "plan_review"
    rev_resp = PlanReviewResponse(action="approve")
    assert rev_resp.plan is None

    attempt = SearchAttempt(
        attempt=0,
        queries=["Data Analyst"],
        change="initial search",
        cumulative_relevant=42,
    )
    assert attempt.attempt == 0


def test_job_posting_and_search_result_optional_fields() -> None:
    """JobPosting and SearchResult handle minimal/missing optional data."""
    p = JobPosting(id="123", title="Data Analyst")
    assert p.company is None
    assert p.salary_min is None
    assert p.salary_is_predicted is None
    assert p.location_area == []

    sr = SearchResult(query="Data Analyst", postings=[p], api_total=1)
    assert sr.error is None
    assert len(sr.postings) == 1


def test_salary_metrics_populations_validator_and_brief_roundtrip() -> None:
    """SalaryMetrics enforces population sum; MarketBrief round-trips JSON."""
    with pytest.raises(ValidationError):
        SalaryMetrics(
            currency="INR",
            disclosed_count=10,
            usable_count=5,
            disclosure_rate=0.2,
            predicted_excluded=2,
            ambiguous_period_excluded=1,
            implausible_excluded=1,  # 5 + 1 + 1 != 10
            sufficient=True,
        )

    salary = SalaryMetrics(
        currency="INR",
        disclosed_count=10,
        usable_count=6,
        disclosure_rate=0.2,
        predicted_excluded=2,
        ambiguous_period_excluded=3,
        implausible_excluded=1,
        p25=800000.0,
        median=1200000.0,
        p75=1600000.0,
        sufficient=True,
        fx=FxInfo(source_currency="INR", rate=1.0, date="2026-12-13"),
        posting_ids=["1", "2", "3", "4", "5", "6"],
    )
    demand = DemandMetrics(
        collected=50,
        duplicates_removed=2,
        relevant_postings=40,
        api_reported_matches=120,
        unique_employers=18,
        top_employers=[EmployerCount(name="Acme", count=4, posting_ids=["1", "2", "3", "4"])],
        posted_last_7_days=15,
        posted_last_30_days=40,
        median_age_days=8.5,
    )
    skills = SkillMetrics(
        skills=[SkillStat(name="SQL", count=30, share=0.75, posting_ids=["1"])],
        postings_analysed=40,
        postings_with_skills=35,
        coverage=0.875,
    )
    metrics = MarketMetrics(demand=demand, salary=salary, skills=skills)

    # Sanity check LLM-facing extraction & narrative models too
    _ = BatchExtraction(items=[PostingSkills(posting_id="1", skills=["SQL"])])
    _ = BriefNarrative(
        summary="Forty relevant postings across 18 employers.",
        insights=[InsightDraft(metric_id="demand.volume", statement="40 postings found.")],
        suggested_title="Data Analyst",
    )
    _ = Fact(
        metric_id="demand.volume",
        category="demand",
        text="40 relevant postings found.",
        supporting_postings=40,
        posting_ids=["1"],
        confidence=Confidence.MEDIUM,
        confidence_reason="20 <= n < 50",
    )

    brief = MarketBrief(
        generated_at=datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc),
        status="complete",
        role="Data Analyst",
        location="Bangalore, India",
        summary="Forty relevant postings across 18 employers.",
        insights=[
            Insight(
                metric_id="demand.volume",
                category="demand",
                statement="40 relevant postings found.",
                confidence=Confidence.MEDIUM,
                confidence_reason="20 <= n < 50",
                supporting_postings=40,
                evidence_posting_ids=["1"],
            )
        ],
        recommendations=Recommendations(
            job_title="Data Analyst",
            salary_band=SalaryBand(
                low=800000.0,
                high=1600000.0,
                currency="INR",
                basis="P25 to P75",
            ),
            top_skills=["SQL"],
        ),
        hiring_outlook=HiringOutlook(
            rating=OutlookRating.COMPETITIVE,
            reason="18 employers are advertising this role. Based on job ads only.",
            confidence=Confidence.MEDIUM,
        ),
        metrics=metrics,
        evidence=[
            EvidencePosting(
                id="1",
                title="Data Analyst",
                company="Acme",
                location="Bangalore",
                url="https://example.com/1",
                created=datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc),
            )
        ],
        run_notes=RunNotes(
            questions_and_answers=[],
            postings_analysed=40,
            assumptions=[],
            search_attempts=[],
            limitations=[],
            errors=[],
            models=["gemini-3.5-flash-lite"],
        ),
    )
    restored = MarketBrief.model_validate_json(brief.model_dump_json())
    assert restored.hiring_outlook.rating is OutlookRating.COMPETITIVE
    assert restored.metrics.salary.median == 1200000.0


def test_enum_restrictions() -> None:
    """Enums reject invalid values."""
    with pytest.raises(ValidationError):
        HiringRequest(seniority="executive")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        HiringRequest(work_mode="freelance")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        HiringOutlook(rating="Easy", reason="n/a", confidence=Confidence.LOW)  # type: ignore[arg-type]


def test_scout_state_contract() -> None:
    """ScoutState exposes all documented keys with expected TypedDict annotations."""
    expected_keys = {
        "request",
        "normalized",
        "pending_questions",
        "clarification_round",
        "qa_log",
        "assumptions",
        "review_plan",
        "plan",
        "messages",
        "tool_rounds",
        "fallback_results",
        "raw_postings",
        "relevant_postings",
        "duplicates_removed",
        "api_total",
        "retry_count",
        "search_attempts",
        "extractions",
        "batch_errors",
        "errors",
        "metrics",
        "brief",
        "brief_markdown",
        "failure",
    }
    hints = get_type_hints(ScoutState, include_extras=True)
    assert set(hints.keys()) == expected_keys
    assert ScoutState.__total__ is False

    state: ScoutState = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "review_plan": False,
        "clarification_round": 0,
    }
    assert state["request"].role == "Data Analyst"
