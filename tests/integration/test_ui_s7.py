"""Offline Streamlit UI integration tests using AppTest (T-29)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from streamlit.testing.v1 import AppTest

from talent_scout.graph import builder as builder_module
from talent_scout.graph.builder import build_graph
from talent_scout.schemas import (
    BatchExtraction,
    BriefNarrative,
    ClarificationQuestion,
    ClarityAssessment,
    JobPosting,
    NormalizedRequest,
    PlanDraft,
    PostingSkills,
    SearchResult,
)


class FakeUILLM:
    """Fake LLM supporting ambiguous -> clarify -> clear -> plan -> extract -> narrative."""

    def __init__(self) -> None:
        self.clarity_calls = 0

    def with_structured_output(self, schema: type) -> RunnableLambda:
        if schema is ClarityAssessment:
            def _clarity(_m: Any) -> ClarityAssessment:
                self.clarity_calls += 1
                if self.clarity_calls == 1:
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

            return RunnableLambda(_clarity)
        if schema is PlanDraft:
            return RunnableLambda(
                lambda _m: PlanDraft(title_variants=["Software Engineer"], broader_titles=[], exclude_terms=[])
            )
        if schema is BatchExtraction:
            return RunnableLambda(
                lambda _m: BatchExtraction(items=[PostingSkills(posting_id="p-0", skills=["Python"])])
            )
        if schema is BriefNarrative:
            return RunnableLambda(
                lambda _m: BriefNarrative(
                    summary="Found 30 relevant postings for Software Engineer in Austin.",
                    insights=[],
                    suggested_title="Software Engineer",
                )
            )
        raise KeyError(schema)

    def bind_tools(self, _tools: Any) -> RunnableLambda:
        return RunnableLambda(lambda _m: AIMessage(content="run fallback"))


@tool(response_format="content_and_artifact")
def fake_ui_search(
    what: str,
    country_code: str,
    where: str = "",
    distance_km: int = 25,
    max_days_old: int = 30,
    pages: int = 1,
) -> tuple[str, SearchResult]:
    """Return 30 offline postings for UI testing."""
    postings = [
        JobPosting(
            id=f"p-{i}",
            title=f"{what} {i}",
            company=f"Employer {i % 16}",
            location_label="Austin, TX",
            description="Python required.",
            redirect_url=f"https://www.adzuna.com/land/ad/{i}",
        )
        for i in range(30)
    ]
    return ("30 found", SearchResult(query=what, postings=postings, api_total=30))


APP_PATH = str(Path(__file__).resolve().parents[2] / "app.py")


def test_t29_ui_validation_clarification_resume_and_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-29: AppTest verifies input validation, interrupt/resume on same thread, brief render, and thread reset."""
    st.cache_resource.clear()
    fake_graph = build_graph(llm=FakeUILLM(), search_tool=fake_ui_search)
    monkeypatch.setattr(builder_module, "build_graph", lambda **_kw: fake_graph)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception

    # 1. Blank submission shows validation error
    at.sidebar.button[2].click().run()  # "Run Scout" form submit button
    assert any("Please enter at least a job role or location" in err.value for err in at.error)

    # 2. Submit ambiguous request ("Engineer", "Texas")
    at.sidebar.text_input(key="role_input").set_value("Engineer")
    at.sidebar.text_input(key="location_input").set_value("Texas")
    at.sidebar.button[2].click().run()
    assert not at.exception

    first_thread = at.session_state["thread_id"]
    assert at.session_state["interrupt_payload"] is not None
    assert at.session_state["interrupt_payload"]["type"] == "clarification"
    assert len(at.radio) == 2

    # 3. Submit clarification answers -> resumes same thread_id and renders brief
    at.radio[0].set_value("Software")
    at.radio[1].set_value("Austin")
    at.main.button[0].click().run()  # "Submit Answers"
    assert not at.exception
    assert at.session_state["thread_id"] == first_thread
    assert at.session_state["interrupt_payload"] is None
    assert at.session_state["result_state"]["brief"].role == "Software Engineer"
    assert any("Not enough disclosed pay data" in info.value for info in at.info)

    # 4. Reset creates a new thread_id
    at.sidebar.button[-1].click().run()  # "New Request / Reset"
    assert at.session_state["thread_id"] != first_thread
    assert at.session_state["result_state"] is None


def test_t29_ui_error_redacts_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-29: Graph error displays user-friendly message without exposing secrets."""
    st.cache_resource.clear()

    class _CrashingGraph:
        def stream(self, *_args: Any, **_kwargs: Any):
            raise RuntimeError("boom app_key=super_secret_123 AIzaSyFakeSecretToken123456")

    monkeypatch.setattr(builder_module, "build_graph", lambda **_kw: _CrashingGraph())

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.sidebar.text_input(key="role_input").set_value("Data Analyst")
    at.sidebar.text_input(key="location_input").set_value("Bangalore")
    at.sidebar.button[2].click().run()
    assert not at.exception
    assert at.error
    err_text = at.error[0].value
    assert "super_secret_123" not in err_text
    assert "AIzaSyFakeSecretToken123456" not in err_text
    assert "[REDACTED]" in err_text


class _ClearFakeUILLM(FakeUILLM):
    """Fake LLM that returns clear on round 1 so plan_review is reached directly."""

    def with_structured_output(self, schema: type) -> RunnableLambda:
        if schema is ClarityAssessment:
            return RunnableLambda(
                lambda _m: ClarityAssessment(
                    is_clear=True,
                    normalized=NormalizedRequest(
                        role_title="Software Engineer",
                        city="Austin",
                        region="Texas",
                        country_code="us",
                        location_label="Austin, Texas",
                    ),
                )
            )
        return super().with_structured_output(schema)


def test_aud005_plan_review_title_variant_validation_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """AUD-005: >8 or empty title variants show validation error without crashing; 8 or corrected variants succeed."""
    st.cache_resource.clear()
    fake_graph = build_graph(llm=_ClearFakeUILLM(), search_tool=fake_ui_search)
    monkeypatch.setattr(builder_module, "build_graph", lambda **_kw: fake_graph)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.sidebar.text_input(key="role_input").set_value("Software Engineer")
    at.sidebar.text_input(key="location_input").set_value("Austin")
    at.sidebar.checkbox[0].check()  # "Review search plan before searching"
    at.sidebar.button[2].click().run()  # "Run Scout"
    assert not at.exception

    thread_id = at.session_state["thread_id"]
    assert at.session_state["interrupt_payload"]["type"] == "plan_review"

    # 1. Empty title variants -> validation error, no crash, state intact
    at.main.text_area(key="plan_review_titles").set_value("   \n  \n")
    at.main.button[1].click().run()  # "Save & Run Edited Plan"
    assert not at.exception
    assert any("at least 1 non-empty title variant" in e.value for e in at.error)
    assert at.session_state["thread_id"] == thread_id
    assert at.session_state["interrupt_payload"]["type"] == "plan_review"

    # 2. >8 title variants (9 lines) -> validation error, no crash, state intact
    nine_titles = "\n".join(f"Software Engineer {i}" for i in range(1, 10))
    at.main.text_area(key="plan_review_titles").set_value(nine_titles)
    at.main.button[1].click().run()
    assert not at.exception
    assert any("Too many title variants (9 entered)" in e.value for e in at.error)
    assert at.session_state["thread_id"] == thread_id
    assert at.session_state["interrupt_payload"]["type"] == "plan_review"

    # 3. Corrected to exactly 8 variants (including duplicates allowed by SearchPlan) -> resumes and completes
    eight_titles = "\n".join(["Software Engineer", "Software Engineer", *(f"SWE {i}" for i in range(6))])
    at.main.text_area(key="plan_review_titles").set_value(eight_titles)
    at.main.button[1].click().run()
    assert not at.exception
    assert at.session_state["thread_id"] == thread_id
    assert at.session_state["interrupt_payload"] is None
    assert at.session_state["result_state"]["brief"].role == "Software Engineer"
    assert len(at.session_state["result_state"]["plan"].title_variants) == 8


def test_aud007_plan_review_approve_and_edit_location_country_wide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUD-007: test Approve Plan path and Save & Run Edited Plan with country-wide (blank) location."""
    # 1. Approve Plan path preserves planned variants and original submitted_request
    st.cache_resource.clear()
    fake_graph_approve = build_graph(llm=_ClearFakeUILLM(), search_tool=fake_ui_search)
    monkeypatch.setattr(builder_module, "build_graph", lambda **_kw: fake_graph_approve)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.sidebar.text_input(key="role_input").set_value("Software Engineer")
    at.sidebar.text_input(key="location_input").set_value("Austin")
    at.sidebar.checkbox[0].check()
    at.sidebar.button[2].click().run()
    assert not at.exception

    tid_1 = at.session_state["thread_id"]
    orig_req = at.session_state["submitted_request"]
    assert at.session_state["interrupt_payload"]["type"] == "plan_review"
    assert any("Review Search Plan" in sh.value for sh in at.subheader)
    assert at.main.text_area(key="plan_review_titles").value == "Software Engineer"
    assert at.main.text_input(key="plan_review_where").value == "Austin"
    assert len(at.main.button) == 2

    at.main.button[0].click().run()  # "Approve Plan"
    assert not at.exception
    assert at.session_state["thread_id"] == tid_1
    assert at.session_state["submitted_request"] == orig_req
    assert at.session_state["interrupt_payload"] is None
    assert at.session_state["result_state"]["plan"].title_variants == ["Software Engineer"]
    assert at.session_state["result_state"]["plan"].where == "Austin"
    assert at.session_state["result_state"]["brief"].role == "Software Engineer"

    # 2. Edit location to blank (country-wide) + custom title variants
    st.cache_resource.clear()
    fake_graph_edit = build_graph(llm=_ClearFakeUILLM(), search_tool=fake_ui_search)
    monkeypatch.setattr(builder_module, "build_graph", lambda **_kw: fake_graph_edit)

    at2 = AppTest.from_file(APP_PATH, default_timeout=45)
    at2.run()
    at2.sidebar.text_input(key="role_input").set_value("Software Engineer")
    at2.sidebar.text_input(key="location_input").set_value("Austin")
    at2.sidebar.checkbox[0].check()
    at2.sidebar.button[2].click().run()

    tid_2 = at2.session_state["thread_id"]
    at2.main.text_area(key="plan_review_titles").set_value("Backend Engineer\nPlatform Engineer")
    at2.main.text_input(key="plan_review_where").set_value("   ")
    at2.main.button[1].click().run()  # "Save & Run Edited Plan"
    assert not at2.exception
    assert at2.session_state["thread_id"] == tid_2
    assert at2.session_state["interrupt_payload"] is None
    assert at2.session_state["result_state"]["plan"].title_variants == [
        "Backend Engineer",
        "Platform Engineer",
    ]
    assert at2.session_state["result_state"]["plan"].where == ""


def test_aud015_error_displays_retry_button_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    """AUD-015: both run_error and graph failure render a Retry button that re-runs and recovers."""
    st.cache_resource.clear()
    calls = 0
    ok_graph = build_graph(llm=_ClearFakeUILLM(), search_tool=fake_ui_search)

    class _FlakyGraph:
        def stream(self, *args: Any, **kwargs: Any):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient network error")
            return ok_graph.stream(*args, **kwargs)

        def get_state(self, config: Any) -> Any:
            return ok_graph.get_state(config)

    monkeypatch.setattr(builder_module, "build_graph", lambda **_kw: _FlakyGraph())

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.sidebar.text_input(key="role_input").set_value("Software Engineer")
    at.sidebar.text_input(key="location_input").set_value("Austin")
    at.sidebar.button[2].click().run()
    assert not at.exception
    assert at.error
    failed_tid = at.session_state["thread_id"]
    retry_btn = next(b for b in at.main.button if b.label == "Retry")

    # Click Retry -> runs on fresh thread_id and renders brief
    retry_btn.click().run()
    assert not at.exception
    assert not at.error
    assert at.session_state["thread_id"] != failed_tid
    assert at.session_state["result_state"]["brief"].role == "Software Engineer"

    # Also verify Retry button appears on terminal graph failure state
    st.cache_resource.clear()

    class _FailureStateGraph:
        def stream(self, *_args: Any, **_kwargs: Any):
            return iter([])

        def get_state(self, _config: Any) -> Any:
            class _Snap:
                interrupts = ()
                values = {"failure": "All job searches failed (timeout)."}
            return _Snap()

    monkeypatch.setattr(builder_module, "build_graph", lambda **_kw: _FailureStateGraph())
    at2 = AppTest.from_file(APP_PATH, default_timeout=45)
    at2.run()
    at2.sidebar.text_input(key="role_input").set_value("Data Analyst")
    at2.sidebar.text_input(key="location_input").set_value("Bangalore")
    at2.sidebar.button[2].click().run()
    assert not at2.exception
    assert any("All job searches failed" in e.value for e in at2.error)
    assert any(b.label == "Retry" for b in at2.main.button)


def test_mta008_missing_location_abandoned_clarification_and_limited_data_ui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MTA-008: blank location triggers clarification, reset abandons safely, limited_data shows warning."""
    st.cache_resource.clear()

    class _LimitedDataFakeUILLM(FakeUILLM):
        pass

    @tool(response_format="content_and_artifact")
    def fake_sparse_search(
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
    ) -> tuple[str, SearchResult]:
        """Return 5 postings."""
        postings = [
            JobPosting(
                id=f"s-{i}",
                title="Data Analyst",
                company=f"Co {i}",
                description="Looking for SQL.",
                redirect_url="https://adzuna.in/jobs/1",
            )
            for i in range(5)
        ]
        return ("5 found", SearchResult(query=what, postings=postings, api_total=5))

    fake_graph = build_graph(llm=_LimitedDataFakeUILLM(), search_tool=fake_sparse_search)
    monkeypatch.setattr(builder_module, "build_graph", lambda **_kw: fake_graph)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    # 1. Missing location with valid role -> pauses at clarification (no blank-input error)
    at.sidebar.text_input(key="role_input").set_value("Data Analyst")
    at.sidebar.text_input(key="location_input").set_value("")
    at.sidebar.button[2].click().run()
    assert not at.exception
    assert not at.error
    assert at.session_state["interrupt_payload"]["type"] == "clarification"
    paused_thread = at.session_state["thread_id"]

    # 2. Abandon clarification via "New Request / Reset" -> new thread, no brief generated
    at.sidebar.button[3].click().run()
    assert not at.exception
    assert at.session_state["thread_id"] != paused_thread
    assert at.session_state["interrupt_payload"] is None
    assert at.session_state["result_state"] is None

    # 3. Complete run with <30 postings -> status="limited_data" renders st.warning banner
    at.sidebar.text_input(key="role_input").set_value("Data Analyst")
    at.sidebar.text_input(key="location_input").set_value("Bangalore")
    at.sidebar.button[2].click().run()
    assert not at.exception
    assert at.session_state["result_state"]["brief"].status == "limited_data"
    assert any("Limited data" in w.value for w in at.warning)
