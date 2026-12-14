"""Unit tests for deduplication, relevance filtering, and routing (T-04, T-05, T-10)."""

from __future__ import annotations

from datetime import datetime, timezone

from langchain_core.messages import AIMessage, ToolMessage

from langgraph.types import Send

from talent_scout.graph.nodes.process import broaden_search
from talent_scout.graph.routing import has_results, route_fetch, route_postings, route_tools
from talent_scout.schemas.posting import JobPosting, SearchResult
from talent_scout.schemas.request import NormalizedRequest
from talent_scout.schemas.search import SearchPlan
from talent_scout.services.dedupe import dedupe_postings, merge_by_id, normalize_company
from talent_scout.services.relevance import filter_relevant, is_relevant


def test_t04_dedupe_same_id_and_fingerprint_and_city_preservation() -> None:
    """T-04: same id merges without counting duplicate; same fingerprint collapses preferring stated salary & newest; different cities kept."""
    t_old = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    t_new = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)

    p1 = JobPosting(id="1", title="Data Analyst", company="Acme Pvt Ltd", location_label="Bangalore", description="SQL Python", created=t_old)
    p1_better = JobPosting(
        id="1",
        title="Data Analyst",
        company="Acme Pvt Ltd",
        location_label="Bangalore",
        description="SQL Python",
        created=t_old,
        salary_min=900000,
        salary_is_predicted=False,
    )
    merged = merge_by_id([p1], [p1_better])
    assert len(merged) == 1
    assert merged[0].salary_min == 900000

    # Different id, same fingerprint (company suffix stripped, punctuation normalized)
    p2 = JobPosting(
        id="2",
        title="Data Analyst!",
        company="Acme Limited",
        location_label="Bangalore",
        description="SQL, Python.",
        created=t_new,
        salary_min=1000000,
        salary_is_predicted=True,  # predicted loses to stated salary
    )
    # Same title and company, different city -> must be kept!
    p3 = JobPosting(
        id="3",
        title="Data Analyst",
        company="Acme Pvt Ltd",
        location_label="Mumbai",
        description="SQL Python",
        created=t_new,
    )

    deduped, removed = dedupe_postings([p1_better, p2, p3])
    assert removed == 1
    assert len(deduped) == 2
    assert {p.id for p in deduped} == {"1", "3"}
    assert normalize_company("Acme Pvt. Ltd.") == "acme"


def test_t05_relevance_filtering() -> None:
    """T-05: Senior Data Analyst kept for Data Analyst; Sr/Jr expanded; Data Entry Operator and exclude terms dropped."""
    senior_da = JobPosting(id="1", title="Senior Data Analyst")
    sr_da = JobPosting(id="2", title="Sr. Data Analyst - SQL")
    entry_op = JobPosting(id="3", title="Data Entry Operator")
    intern_da = JobPosting(id="4", title="Data Analyst Intern")
    empty_title = JobPosting(id="5", title="   ")

    assert is_relevant(senior_da, ["Data Analyst"], ["intern"]) is True
    assert is_relevant(sr_da, ["Senior Data Analyst"], ["intern"]) is True
    assert is_relevant(entry_op, ["Data Analyst"], ["intern"]) is False
    assert is_relevant(intern_da, ["Data Analyst"], ["intern"]) is False
    assert is_relevant(empty_title, ["Data Analyst"], []) is False

    kept = filter_relevant([senior_da, sr_da, entry_op, intern_da], ["Data Analyst"], ["intern"])
    assert [p.id for p in kept] == ["1", "2"]


def test_t10_routing_branches() -> None:
    """T-10: every branch of route_fetch, route_tools, route_postings, has_results."""
    sr_msg = ToolMessage(
        content="ok",
        tool_call_id="c1",
        artifact=SearchResult(query="Data Analyst", postings=[]),
    )
    err_tool_msg = ToolMessage(content="bad args", tool_call_id="c2")
    ai_with_call = AIMessage(content="", tool_calls=[{"id": "c1", "name": "search_jobs", "args": {}}])
    ai_no_call = AIMessage(content="done")

    assert has_results({"messages": [err_tool_msg]}) is False
    assert has_results({"messages": [sr_msg]}) is True

    assert route_fetch({"messages": [ai_with_call]}) == "tools"
    assert route_fetch({"messages": [sr_msg, ai_no_call]}) == "process_postings"
    assert route_fetch({"messages": [ai_no_call]}) == "fallback_search"

    assert route_tools({"tool_rounds": 1, "messages": []}) == "fetch_agent"
    assert route_tools({"tool_rounds": 3, "messages": [sr_msg]}) == "process_postings"
    assert route_tools({"tool_rounds": 3, "messages": [err_tool_msg]}) == "fallback_search"

    assert route_postings({"failure": "all failed"}) == "__end__"
    assert route_postings({"relevant_postings": [JobPosting(id="1", title="DA")], "retry_count": 0}) == "broaden_search"
    assert route_postings({"relevant_postings": [], "retry_count": 2}) == "compute_metrics"
    sends = route_postings({"relevant_postings": [JobPosting(id=str(i), title="DA") for i in range(30)], "retry_count": 0})
    assert isinstance(sends, list) and len(sends) == 1 and isinstance(sends[0], Send)


def test_aud010_broaden_and_relevance_reject_generic_single_word_role_drift() -> None:
    """AUD-010: single-word generic broader titles do not admit off-target roles; retry 2 keeps primary role."""
    active = ["Data Analyst", "Analyst"]
    assert is_relevant(JobPosting(id="1", title="Data Analyst II"), active) is True
    assert is_relevant(JobPosting(id="2", title="Process Analyst Human Resource Operations"), active) is False
    assert is_relevant(JobPosting(id="3", title="Risk Analyst II"), active) is False
    assert is_relevant(JobPosting(id="4", title="Market Analyst"), active) is False

    # Single-word primary title still works when no multi-word title is present
    assert is_relevant(JobPosting(id="5", title="Software Engineer"), ["Engineer"]) is True

    plan = SearchPlan(
        title_variants=["Mid Data Analyst hybrid"],
        broader_titles=["Analyst", "Business Intelligence Analyst"],
        country_code="in",
        where="Bangalore",
        broader_where="Karnataka",
    )
    norm = NormalizedRequest(
        role_title="Data Analyst",
        city="Bangalore",
        region="Karnataka",
        country_code="in",
        location_label="Bangalore, India",
    )

    r1 = broaden_search({"plan": plan, "retry_count": 0})
    assert "Analyst" not in r1["plan"].title_variants
    assert "Business Intelligence Analyst" in r1["plan"].title_variants

    r2 = broaden_search({"plan": r1["plan"], "retry_count": 1, "normalized": norm})
    assert r2["plan"].title_variants[0] == "Data Analyst"
    assert r2["plan"].where == "Karnataka"
