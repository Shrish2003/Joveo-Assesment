"""Unit tests for salary, FX, skills, demand, and confidence services (T-06, T-07, T-33, T-34, T-35)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import respx

from talent_scout.integrations.fx import clear_fx_cache, get_fx_rate
from talent_scout.schemas.analysis import Confidence, FxInfo, PostingSkills
from talent_scout.schemas.posting import JobPosting
from talent_scout.services.confidence import (
    demand_confidence,
    salary_confidence,
    skills_confidence,
)
from talent_scout.services.demand import compute_demand_metrics
from talent_scout.services.salary import compute_salary_metrics, detect_pay_period_multiplier
from talent_scout.services.skills import aggregate_skills, filter_hallucinated_skills


def _p(
    pid: str,
    *,
    title: str = "Data Analyst",
    desc: str = "",
    smin: float | None = None,
    smax: float | None = None,
    pred: bool | None = False,
    company: str | None = "Acme",
    created: datetime | None = None,
) -> JobPosting:
    return JobPosting(
        id=pid,
        title=title,
        description=desc,
        salary_min=smin,
        salary_max=smax,
        salary_is_predicted=pred,
        company=company,
        created=created,
    )


def test_t06_salary_periods_quartiles_and_exclusions() -> None:
    """T-06: hourly/monthly conversion only with matching evidence, predicted & implausible excluded, hand-checked quartiles."""
    postings = [
        _p("1", desc="Pays 50 per hour.", smin=50, smax=50),                 # 50 * 2080 = 104,000
        _p("2", desc="Salary 10000 per month.", smin=10000, smax=10000),      # 10,000 * 12 = 120,000
        _p("3", desc="80000 per year base.", smin=80000, smax=80000),         # 80,000
        _p("4", desc="90k - 110k per year.", smin=90000, smax=110000),        # 100,000
        _p("5", desc="140000 per year.", smin=140000, smax=140000),           # 140,000
        _p("6", desc="Predicted 99999 per year.", smin=99999, pred=True),     # predicted -> excluded
        _p("7", desc="Too low 500 per year.", smin=500, smax=500),            # implausible USD -> excluded
        _p("8", desc="No period marker.", smin=95000, smax=95000),            # ambiguous -> excluded
    ]
    metrics, notes = compute_salary_metrics(postings, "USD", salary_period_setting="unconfirmed")
    assert notes == []
    assert metrics.predicted_excluded == 1
    assert metrics.disclosed_count == 7
    assert metrics.ambiguous_period_excluded == 1
    assert metrics.implausible_excluded == 1
    assert metrics.usable_count == 5
    assert metrics.sufficient is True
    # Sorted usable: [80000, 100000, 104000, 120000, 140000] -> P25=100000, median=104000, P75=120000
    assert metrics.p25 == 100000.0
    assert metrics.median == 104000.0
    assert metrics.p75 == 120000.0
    assert metrics.disclosure_rate == 7 / 8


def test_t06_under_5_usable_gives_no_quartiles() -> None:
    """T-06: <5 usable salaries yields sufficient=False and None quartiles."""
    postings = [
        _p(str(i), desc="100000 per year", smin=100000, smax=100000) for i in range(4)
    ]
    metrics, _ = compute_salary_metrics(postings, "USD")
    assert metrics.sufficient is False
    assert metrics.p25 is None
    assert metrics.median is None
    assert metrics.p75 is None


def test_t33_ambiguous_pay_period_rules() -> None:
    """T-33: no marker while unconfirmed, non-matching marker amount, conflicting markers, small value."""
    postings = [
        _p("1", desc="Competitive package", smin=100000),
        _p("2", desc="Bonus 500 per month", smin=100000),
        _p("3", desc="50 per hour or 100000 per year", smin=50, smax=100000),
        _p("4", desc="No marker", smin=50),
    ]
    m_unconf, _ = compute_salary_metrics(postings, "USD", salary_period_setting="unconfirmed")
    assert m_unconf.ambiguous_period_excluded == 4
    assert m_unconf.usable_count == 0

    m_annual, notes = compute_salary_metrics(postings, "USD", salary_period_setting="annual")
    # Posting 1 (100000) has no marker -> annual (usable); Posting 4 (50) -> annual -> implausible!
    assert m_annual.usable_count == 1
    assert m_annual.implausible_excluded == 1
    assert m_annual.ambiguous_period_excluded == 2
    assert any("annual convention" in n for n in notes)


def test_t34_predicted_unknown_and_disclosed_populations() -> None:
    """T-34: only salary_is_predicted is False counts as disclosed; populations sum cleanly."""
    postings = [
        _p("1", desc="100000 per year", smin=100000, pred=False),
        _p("2", desc="100000 per year", smin=100000, pred=True),
        _p("3", desc="100000 per year", smin=100000, pred=None),
        _p("4", desc="No salary"),
    ]
    m, _ = compute_salary_metrics(postings, "USD")
    assert m.disclosed_count == 1
    assert m.predicted_excluded == 2
    assert m.disclosure_rate == 1 / 4
    assert m.usable_count + m.ambiguous_period_excluded + m.implausible_excluded == m.disclosed_count


@respx.mock
def test_t35_fx_conversion_and_failure_fallback() -> None:
    """T-35: Frankfurter FX conversion applied before quartiles; failure keeps local currency."""
    clear_fx_cache()
    respx.get("https://api.frankfurter.dev/v1/latest").mock(
        return_value=httpx.Response(200, json={"date": "2026-12-13", "rates": {"USD": 0.012}})
    )
    fx = get_fx_rate("INR", "USD")
    assert fx is not None
    assert fx.rate == 0.012

    postings = [
        _p(str(i), desc="1000000 per year", smin=1_000_000, smax=1_000_000) for i in range(5)
    ]
    converted, _ = compute_salary_metrics(postings, "INR", target_currency="USD", fx=fx)
    assert converted.currency == "USD"
    assert converted.median == 12_000.0
    assert converted.fx == fx

    # Failure path
    clear_fx_cache()
    respx.get("https://api.frankfurter.dev/v1/latest").mock(side_effect=httpx.ConnectTimeout("timeout"))
    assert get_fx_rate("INR", "EUR") is None

    unconverted, notes = compute_salary_metrics(postings, "INR", target_currency="EUR", fx=None)
    assert unconverted.currency == "INR"
    assert unconverted.fx is None
    assert unconverted.median == 1_000_000.0
    assert any("FX conversion to EUR unavailable" in n for n in notes)


def test_t07_skills_normalization_and_hallucination_guard() -> None:
    """T-07: Postgres+PostgreSQL in one ad count once; hallucinated skill dropped; coverage accurate."""
    p1 = _p("1", title="Data Analyst", desc="Need Postgres, PostgreSQL, Python, and ms excel skills.")
    p2 = _p("2", title="Data Analyst", desc="SQL and PowerBI required.")
    p3 = _p("3", title="Data Analyst", desc="No technical tools listed.")

    kept1 = filter_hallucinated_skills(p1, ["Postgres", "PostgreSQL", "Python", "ms excel skills", "Kubernetes"])
    assert "Kubernetes" not in kept1
    assert "Python" in kept1

    kept2 = filter_hallucinated_skills(p2, ["SQL", "PowerBI", "Rust"])
    assert "Rust" not in kept2

    metrics = aggregate_skills(
        [p1, p2, p3],
        [
            PostingSkills(posting_id="1", skills=kept1),
            PostingSkills(posting_id="2", skills=kept2),
        ],
    )
    by_name = {s.name: s for s in metrics.skills}
    assert by_name["PostgreSQL"].count == 1
    assert by_name["Excel"].count == 1
    assert by_name["Power BI"].count == 1
    assert metrics.postings_analysed == 3
    assert metrics.postings_with_skills == 2
    assert metrics.coverage == 2 / 3


def test_demand_and_confidence_rules() -> None:
    """Demand excludes unnamed employers and computes recency; confidence caps apply."""
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    relevant = [
        _p("1", company="Acme Pvt Ltd", created=now - timedelta(days=2)),
        _p("2", company="Acme Limited", created=now - timedelta(days=10)),
        _p("3", company=None, created=now - timedelta(days=40)),
    ]
    demand = compute_demand_metrics(
        raw_postings=[*relevant, _p("4")],
        relevant_postings=relevant,
        duplicates_removed=1,
        api_reported_matches=120,
        now=now,
    )
    assert demand.collected == 4
    assert demand.relevant_postings == 3
    assert demand.unique_employers == 1
    assert demand.top_employers[0].count == 2
    assert demand.posted_last_7_days == 1
    assert demand.posted_last_30_days == 2
    assert demand.median_age_days == 10.0

    assert demand_confidence(25)[0] is Confidence.LOW
    assert demand_confidence(55)[0] is Confidence.HIGH
    assert salary_confidence(60, 60, 0.15, 50, 100, 110)[0] is Confidence.MEDIUM
    assert skills_confidence(60, 60, 0.50, 0)[0] is Confidence.MEDIUM
    assert skills_confidence(60, 60, 0.90, 1)[0] is Confidence.MEDIUM


def test_aud004_rejects_generic_verbs_and_preserves_legitimate_skills() -> None:
    """AUD-004: reject generic verbs/duty clauses while preserving legitimate multi-word & technical skills."""
    p1 = _p(
        "1",
        title="Software Engineer",
        desc=(
            "Responsible for developing, testing, working, and designing software applications. "
            "Must know Python, SQL, Software Testing, Test Automation, Design Patterns, and Power BI."
        ),
    )
    p2 = _p(
        "2",
        title="ML Engineer",
        desc="Ability in using ML and Machine Learning; document embedded or distributed software applications.",
    )
    p3 = _p("3", title="Analyst", desc="")
    p4 = _p("4", title="Analyst", desc="SQL")

    raw_1 = [
        "developing",
        "test",
        "testing",
        "designing software applications",
        "working",
        "responsible",
        "Python",
        "python",
        "SQL",
        "Software Testing",
        "Test Automation",
        "Design Patterns",
        "Power BI",
    ]
    raw_2 = [
        "ability",
        "using",
        "ML",
        "Machine Learning",
        "document embedded or distributed software applications",
    ]
    kept1 = filter_hallucinated_skills(p1, raw_1)
    kept2 = filter_hallucinated_skills(p2, raw_2)
    kept3 = filter_hallucinated_skills(p3, ["Python"])
    kept4 = filter_hallucinated_skills(p4, ["SQL", "developing"])

    assert kept3 == []
    metrics = aggregate_skills(
        [p1, p2, p3, p4],
        [
            PostingSkills(posting_id="1", skills=kept1),
            PostingSkills(posting_id="2", skills=kept2),
            PostingSkills(posting_id="3", skills=kept3),
            PostingSkills(posting_id="4", skills=kept4),
        ],
    )
    by_name = {s.name: s for s in metrics.skills}
    for rejected in (
        "developing",
        "test",
        "testing",
        "designing software applications",
        "working",
        "responsible",
        "ability",
        "using",
        "document embedded or distributed software applications",
    ):
        assert rejected not in by_name

    for preserved in ("Python", "SQL", "Software Testing", "Test Automation", "Design Patterns", "Power BI", "Machine Learning"):
        assert preserved in by_name

    assert by_name["SQL"].count == 2
    assert by_name["SQL"].posting_ids == ["1", "4"]
    assert by_name["Machine Learning"].count == 1
    assert metrics.postings_analysed == 4
    assert metrics.postings_with_skills == 3


def test_aud013_salary_range_regex_currency_and_to_separator() -> None:
    """AUD-013: ranges with currency symbols and 'to' match; stray 't'/'o' chars do not."""
    # Only salary_min present, so range must capture first bound across '- $100,000'
    p_usd = _p("1", desc="Pay $80,000 - $100,000 per year.", smin=80_000, smax=None)
    assert detect_pay_period_multiplier(p_usd) == 1

    # 'to' separator for hourly range
    p_hr = _p("2", desc="Rate 45 to $55 per hour.", smin=45, smax=None)
    assert detect_pay_period_multiplier(p_hr) == 2080

    # INR lakh range with rupee symbol
    p_inr = _p("3", desc="CTC ₹8 lakh – ₹12 lakh per year.", smin=800_000, smax=None)
    assert detect_pay_period_multiplier(p_inr) == 1

    # Stray 't' should NOT act as a range separator linking 80000 to 100000
    p_bad_sep = _p("4", desc="80000 t 100000 per year", smin=80_000, smax=None)
    assert detect_pay_period_multiplier(p_bad_sep) is None


def test_aud014_skill_guard_boundaries_and_case_sensitive_go_r() -> None:
    """AUD-014: .net does not match example.net; lowercase 'go'/'r' do not match Go/R."""
    p_false = _p(
        "1",
        title="Backend Developer",
        desc="Visit https://example.net to go apply; option r is available.",
    )
    assert filter_hallucinated_skills(p_false, [".NET", "Go", "R"]) == []

    p_true = _p(
        "2",
        title="Platform Engineer",
        desc="Experience with .NET Core, Go, Golang, R, and C++.",
    )
    kept = filter_hallucinated_skills(p_true, [".NET", "Go", "R", "C++"])
    assert kept == [".NET", "Go", "R", "C++"]


@respx.mock
def test_mta008_mixed_currency_excluded_and_fx_rejects_bool() -> None:
    """MTA-008: mixed currencies are never combined into one band; FX rejects JSON booleans."""
    postings = [
        _p("1", smin=1_000_000, smax=1_200_000, pred=False, desc="INR 1000000 per annum"),
        _p("2", smin=120_000, smax=140_000, pred=False, desc="USD 120000 per year"),
    ]
    metrics, notes = compute_salary_metrics(postings, source_currency="INR")
    assert metrics.disclosed_count == 1
    assert metrics.usable_count == 1
    assert any("currencies other than INR" in n for n in notes)

    clear_fx_cache()
    respx.get("https://api.frankfurter.dev/v1/latest").mock(
        return_value=httpx.Response(200, json={"date": "2026-12-14", "rates": {"USD": True}})
    )
    assert get_fx_rate("INR", "USD") is None
