"""Streamlit entry point for the Joveo Talent Market Scout Agent (TS §5)."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command
from pydantic import ValidationError

from talent_scout.config import build_run_config, get_settings
from talent_scout.graph.builder import build_graph
from talent_scout.logging_setup import redact_secrets, setup_logging
from talent_scout.schemas.request import HiringRequest, Seniority, WorkMode
from ui.components import (
    FRIENDLY_NODE_LABELS,
    render_brief,
    render_clarification_form,
    render_plan_review_form,
)


@st.cache_resource
def get_compiled_graph() -> Any:
    """Compile and cache the LangGraph workflow so MemorySaver survives reruns."""
    return build_graph()


def _init_session() -> None:
    defaults: dict[str, Any] = {
        "thread_id": str(uuid.uuid4()),
        "interrupt_payload": None,
        "result_state": None,
        "run_error": None,
        "submitted_request": None,
        "submitted_review_plan": False,
        "role_input": "",
        "location_input": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_session() -> None:
    st.session_state["thread_id"] = str(uuid.uuid4())
    st.session_state["interrupt_payload"] = None
    st.session_state["result_state"] = None
    st.session_state["run_error"] = None
    st.session_state["submitted_request"] = None
    st.session_state["submitted_review_plan"] = False


def _execute_graph(graph: Any, graph_input: Any, thread_id: str) -> None:
    """Stream graph execution into `st.status`, capturing interrupts or final state."""
    config = build_run_config(thread_id)
    settings = get_settings()
    secrets = (settings.adzuna_app_id, settings.adzuna_app_key, settings.google_api_key)

    st.session_state["interrupt_payload"] = None
    st.session_state["run_error"] = None

    try:
        with st.status("Running Talent Market Scout...", expanded=True) as status:
            for chunk in graph.stream(graph_input, config, stream_mode="updates"):
                if not isinstance(chunk, dict):
                    continue
                if "__interrupt__" in chunk:
                    interrupts = chunk["__interrupt__"]
                    if interrupts:
                        st.session_state["interrupt_payload"] = interrupts[0].value
                    status.update(label="Paused for user input", state="complete")
                    return
                for node_name in chunk:
                    label = FRIENDLY_NODE_LABELS.get(node_name, f"Running {node_name}...")
                    status.write(label)

            snap = graph.get_state(config)
            if snap.interrupts:
                st.session_state["interrupt_payload"] = snap.interrupts[0].value
                status.update(label="Paused for user input", state="complete")
                return

            st.session_state["result_state"] = dict(snap.values)
            status.update(label="Completed", state="complete")
    except Exception as exc:  # noqa: BLE001 - never show raw traceback or secrets
        st.session_state["run_error"] = (
            "An error occurred while running the scout agent: "
            f"{redact_secrets(str(exc), secrets)}"
        )


def main() -> None:
    """Render the Streamlit Talent Market Scout application."""
    st.set_page_config(page_title="Talent Market Scout", layout="wide")
    settings = get_settings()
    setup_logging(
        settings.log_level,
        secrets=(settings.adzuna_app_id, settings.adzuna_app_key, settings.google_api_key),
    )
    _init_session()

    st.title("Joveo Talent Market Scout Agent")
    st.caption("Evidence-backed hiring market intelligence powered by LangGraph & The Adzuna API.")

    with st.sidebar:
        st.header("Hiring Request")
        ex1, ex2 = st.columns(2)
        if ex1.button("Example: Clear"):
            st.session_state["role_input"] = "Data Analyst"
            st.session_state["location_input"] = "Bangalore"
            _reset_session()
        if ex2.button("Example: Ambiguous"):
            st.session_state["role_input"] = "Engineer"
            st.session_state["location_input"] = "Texas"
            _reset_session()

        with st.form("hiring_request_form"):
            role = st.text_input("Job role *", key="role_input", max_chars=120)
            location = st.text_input("Location *", key="location_input", max_chars=120)
            seniority = st.selectbox(
                "Seniority (optional)",
                options=[s.value for s in Seniority],
                index=0,
            )
            work_mode = st.selectbox(
                "Work mode (optional)",
                options=[w.value for w in WorkMode],
                index=0,
            )
            currency = st.text_input("Currency (optional, 3-letter ISO e.g. USD, INR)", max_chars=3)
            target_postings = st.slider("Target postings", min_value=30, max_value=500, value=150, step=10)
            details = st.text_area("Additional details (optional)", max_chars=1000)
            review_plan = st.checkbox("Review search plan before searching", value=False)
            submitted = st.form_submit_button("Run Scout", type="primary")

        if st.button("New Request / Reset"):
            _reset_session()
            st.rerun()

    if submitted:
        clean_currency = currency.strip().upper() or None
        clean_details = details.strip() or None
        if not role.strip() and not location.strip():
            st.error("Please enter at least a job role or location before running.")
        else:
            try:
                req = HiringRequest(
                    role=role,
                    location=location,
                    details=clean_details,
                    seniority=Seniority(seniority),
                    work_mode=WorkMode(work_mode),
                    currency=clean_currency,
                    target_postings=target_postings,
                )
            except ValidationError as exc:
                st.error(f"Invalid input: {exc.errors()[0]['msg']}")
            else:
                _reset_session()
                st.session_state["submitted_request"] = req
                st.session_state["submitted_review_plan"] = review_plan
                graph = get_compiled_graph()
                _execute_graph(
                    graph,
                    {"request": req, "review_plan": review_plan},
                    st.session_state["thread_id"],
                )

    def _render_retry_button(button_key: str) -> None:
        saved_req = st.session_state.get("submitted_request")
        if saved_req is not None and st.button("Retry", key=button_key, type="primary"):
            saved_rev = bool(st.session_state.get("submitted_review_plan", False))
            _reset_session()
            st.session_state["submitted_request"] = saved_req
            st.session_state["submitted_review_plan"] = saved_rev
            _execute_graph(
                get_compiled_graph(),
                {"request": saved_req, "review_plan": saved_rev},
                st.session_state["thread_id"],
            )
            st.rerun()

    if st.session_state.get("run_error"):
        st.error(st.session_state["run_error"])
        _render_retry_button("retry_after_exception")

    interrupt_payload = st.session_state.get("interrupt_payload")
    if isinstance(interrupt_payload, dict):
        if interrupt_payload.get("type") == "plan_review":
            resume_val = render_plan_review_form(interrupt_payload)
        else:
            resume_val = render_clarification_form(interrupt_payload)

        if resume_val is not None:
            graph = get_compiled_graph()
            _execute_graph(graph, Command(resume=resume_val), st.session_state["thread_id"])
            st.rerun()

    result_state = st.session_state.get("result_state")
    if isinstance(result_state, dict):
        if result_state.get("failure"):
            st.error(result_state["failure"])
            _render_retry_button("retry_after_failure")
        elif result_state.get("brief") is not None:
            norm = result_state.get("normalized")
            country = norm.country_code if norm else "us"
            render_brief(
                result_state["brief"],
                result_state.get("brief_markdown", ""),
                country_code=country,
            )


if __name__ == "__main__":
    main()
