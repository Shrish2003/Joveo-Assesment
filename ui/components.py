"""Streamlit UI rendering components for Talent Market Scout (TS §5)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from talent_scout.logging_setup import sanitize_public_url
from talent_scout.schemas.brief import MarketBrief
from talent_scout.schemas.search import SearchPlan

FRIENDLY_NODE_LABELS: dict[str, str] = {
    "assess_request": "Checking request clarity...",
    "ask_clarification": "Waiting for clarification answers...",
    "plan_search": "Drafting search plan...",
    "review_plan": "Reviewing search plan...",
    "fetch_agent": "Planning job-ad tool calls...",
    "tools": "Searching Adzuna job postings...",
    "fallback_search": "Running direct fallback search...",
    "process_postings": "Deduplicating and filtering postings...",
    "broaden_search": "Broadening search parameters...",
    "extract_batch": "Extracting skills from posting batch...",
    "compute_metrics": "Computing demand, salary, and skill metrics...",
    "write_brief": "Writing and verifying talent market brief...",
}

_ADZUNA_DOMAINS: dict[str, str] = {
    "gb": "https://www.adzuna.co.uk",
    "us": "https://www.adzuna.com",
    "in": "https://www.adzuna.in",
    "ca": "https://www.adzuna.ca",
    "au": "https://www.adzuna.com.au",
    "nz": "https://www.adzuna.co.nz",
    "sg": "https://www.adzuna.sg",
    "za": "https://www.adzuna.co.za",
    "br": "https://www.adzuna.com.br",
    "mx": "https://www.adzuna.mx",
    "pl": "https://www.adzuna.pl",
    "ch": "https://www.adzuna.ch",
    "de": "https://www.adzuna.de",
    "fr": "https://www.adzuna.fr",
    "nl": "https://www.adzuna.nl",
    "at": "https://www.adzuna.at",
    "be": "https://www.adzuna.be",
    "es": "https://www.adzuna.es",
    "it": "https://www.adzuna.it",
}


def render_clarification_form(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Render clarification questions; return `{'answers': ...}` on submit, else None."""
    round_num = payload.get("round", 1)
    questions = payload.get("questions", [])
    st.subheader(f"Clarification Needed (Round {round_num})")
    with st.form(key=f"clarification_form_{round_num}"):
        answers: dict[str, str] = {}
        for q in questions:
            qid = q["id"]
            st.markdown(f"**{q['question']}**")
            options: list[str] = q.get("options") or []
            if options:
                choice = st.radio(
                    "Select an option",
                    options=[*options, "Other (type below)"],
                    key=f"clarify_radio_{round_num}_{qid}",
                    label_visibility="collapsed",
                )
                custom = st.text_input(
                    "Or enter custom answer",
                    key=f"clarify_text_{round_num}_{qid}",
                )
                answers[qid] = custom.strip() if (choice == "Other (type below)" or custom.strip()) else choice
            else:
                answers[qid] = st.text_input(
                    "Your answer",
                    key=f"clarify_free_{round_num}_{qid}",
                ).strip()

        submitted = st.form_submit_button("Submit Answers", type="primary")
        if submitted:
            return {"answers": answers}
    return None


def render_plan_review_form(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Render optional search-plan review form; return resume dict on submit, else None."""
    plan_dict = payload.get("plan", {})
    st.subheader("Review Search Plan")
    with st.form(key="plan_review_form"):
        titles_text = st.text_area(
            "Title variants (one per line, 1-8 allowed)",
            value="\n".join(plan_dict.get("title_variants", [])),
            key="plan_review_titles",
            help="Enter between 1 and 8 job title variants, one per line.",
        )
        where_val = st.text_input(
            "Location filter (leave blank for country-wide)",
            value=plan_dict.get("where", ""),
            key="plan_review_where",
        )
        col1, col2 = st.columns(2)
        approve = col1.form_submit_button("Approve Plan", type="primary")
        apply_edit = col2.form_submit_button("Save & Run Edited Plan")
        if approve:
            return {"action": "approve"}
        if apply_edit:
            variants = [line.strip() for line in titles_text.splitlines() if line.strip()]
            if not variants:
                st.error("Please enter at least 1 non-empty title variant (maximum 8).")
                return None
            if len(variants) > 8:
                st.error(
                    f"Too many title variants ({len(variants)} entered). "
                    "Please enter at most 8 title variants (one per line)."
                )
                return None
            try:
                edited = SearchPlan.model_validate(
                    {
                        **plan_dict,
                        "title_variants": variants,
                        "where": where_val.strip(),
                    }
                )
            except ValidationError as exc:
                st.error(f"Invalid search plan: {exc.errors()[0]['msg']}")
                return None
            return {"action": "edit", "plan": edited.model_dump()}
    return None


def render_brief(brief: MarketBrief, brief_markdown: str, country_code: str = "us") -> None:
    """Render the complete MarketBrief layout without performing any computation."""
    if brief.status == "limited_data":
        st.warning(
            "Limited data: fewer postings than target or partial errors occurred. "
            "See Run notes for details."
        )

    st.header(f"{brief.role} — {brief.location}")
    outlook = brief.hiring_outlook
    st.info(
        f"**Hiring Outlook: {outlook.rating.value}** (Confidence: {outlook.confidence.value}) — "
        f"{outlook.reason}"
    )

    d = brief.metrics.demand
    s = brief.metrics.salary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Relevant Postings", d.relevant_postings)
    c2.metric("Median Pay", f"{s.median:,.0f} {s.currency}" if s.median is not None else "Insufficient data")
    c3.metric("Pay Disclosure", f"{s.disclosure_rate:.0%}")
    c4.metric("Named Employers", d.unique_employers)

    st.subheader("Executive Summary")
    st.write(brief.summary)

    st.subheader("Recommendations")
    rec = brief.recommendations
    st.markdown(f"- **Suggested Job Title:** {rec.job_title}")
    if rec.salary_band is not None:
        sb = rec.salary_band
        st.markdown(
            f"- **Recommended Salary Band:** {sb.low:,.0f} – {sb.high:,.0f} {sb.currency}/{sb.period} ({sb.basis})"
        )
    else:
        st.markdown(f"- **Salary Band:** {rec.salary_note or 'Insufficient disclosed pay data.'}")
    st.markdown(
        f"- **Top Skills to Lead JD:** {', '.join(rec.top_skills) if rec.top_skills else 'None identified in snippets'}"
    )

    st.subheader("Market Insights")
    for ins in brief.insights:
        st.markdown(
            f"- **`{ins.confidence.value}` · {ins.supporting_postings} postings:** {ins.statement}"
        )

    col_sk, col_emp = st.columns(2)
    with col_sk:
        st.subheader("Top Skills")
        if brief.metrics.skills.skills:
            df_sk = pd.DataFrame(
                [{"Skill": st_item.name, "Postings": st_item.count} for st_item in brief.metrics.skills.skills]
            ).set_index("Skill")
            st.bar_chart(df_sk)
        else:
            st.caption("No skills extracted from the analysed postings.")

    with col_emp:
        st.subheader("Top Employers")
        if d.top_employers:
            df_emp = pd.DataFrame(
                [{"Employer": emp.name, "Postings": emp.count} for emp in d.top_employers]
            ).set_index("Employer")
            st.bar_chart(df_emp)
        else:
            st.caption("No named employers in the analysed postings.")

    st.subheader("Salary Range (Annual)")
    if s.sufficient and s.p25 is not None and s.median is not None and s.p75 is not None:
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("P25", f"{s.p25:,.0f} {s.currency}")
        sc2.metric("Median", f"{s.median:,.0f} {s.currency}")
        sc3.metric("P75", f"{s.p75:,.0f} {s.currency}")
    else:
        st.info(f"Not enough disclosed pay data (n={s.usable_count}).")

    st.subheader("Evidence Postings")
    if brief.evidence:
        rows = [
            {
                "Title": ev.title,
                "Company": ev.company or "Unnamed",
                "Location": ev.location,
                "URL": sanitize_public_url(ev.url),
            }
            for ev in brief.evidence[:25]
        ]
        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            column_config={"URL": st.column_config.LinkColumn("Job Ad")},
            hide_index=True,
        )
    else:
        st.caption("No evidence postings available.")

    with st.expander("Run Notes"):
        rn = brief.run_notes
        st.write(f"**Postings analysed:** {rn.postings_analysed}")
        if rn.questions_and_answers:
            st.write("**Clarifications:**")
            for qa in rn.questions_and_answers:
                st.write(f"- R{qa.round}: {qa.question} → {qa.answer}")
        if rn.assumptions:
            st.write("**Assumptions:**")
            for a in rn.assumptions:
                st.write(f"- {a}")
        if rn.limitations:
            st.write("**Limitations:**")
            for lim in rn.limitations:
                st.write(f"- {lim}")
        if rn.errors:
            st.write("**Errors:**")
            for err in rn.errors:
                st.write(f"- {err}")

    st.subheader("Downloads")
    dc1, dc2 = st.columns(2)
    dc1.download_button(
        "Download brief.json",
        data=brief.model_dump_json(indent=2),
        file_name="brief.json",
        mime="application/json",
    )
    dc2.download_button(
        "Download brief.md",
        data=brief_markdown,
        file_name="brief.md",
        mime="text/markdown",
    )

    domain = _ADZUNA_DOMAINS.get(country_code.lower(), "https://www.adzuna.com")
    st.caption(f"[Jobs by Adzuna]({domain}) · Data: The Adzuna API")
