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
            title=f"Software Engineer {i}",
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

    at = AppTest.from_file(APP_PATH, default_timeout=15)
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

    at = AppTest.from_file(APP_PATH, default_timeout=15)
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
