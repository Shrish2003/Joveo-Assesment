"""Deterministic Markdown renderer for MarketBrief (INPUT_OUTPUT_SCHEMAS.md §7)."""

from __future__ import annotations

from talent_scout.schemas.brief import MarketBrief


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("[", "\\[").replace("]", "\\]")


def _safe_http_url(url: str) -> str:
    stripped = url.strip()
    if stripped.startswith(("https://", "http://")):
        return stripped
    return ""


def _fmt_money(amount: float | None, currency: str) -> str:
    if amount is None:
        return "N/A"
    return f"{amount:,.0f} {currency}"


def render_markdown(brief: MarketBrief) -> str:
    """Render a validated MarketBrief into the documented Markdown report."""
    lines: list[str] = []
    date_str = brief.generated_at.strftime("%Y-%m-%d %H:%M UTC")
    lines.append(f"# Talent Market Brief: {brief.role}, {brief.location}")
    lines.append(f"_Generated {date_str} · Status: {brief.status}_")
    lines.append("")

    # Hiring outlook
    lines.append(f"## Hiring outlook: {brief.hiring_outlook.rating.value}")
    lines.append(
        f"{brief.hiring_outlook.reason} (confidence: {brief.hiring_outlook.confidence.value})"
    )
    lines.append("")

    # Summary
    lines.append("## Summary")
    lines.append(brief.summary)
    lines.append("")

    # Key numbers
    d = brief.metrics.demand
    s = brief.metrics.salary
    lines.append("## Key numbers")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Relevant postings | {d.relevant_postings} |")
    lines.append(f"| Named employers | {d.unique_employers} |")
    lines.append(f"| Median pay | {_fmt_money(s.median, s.currency)} |")
    if s.p25 is not None and s.p75 is not None:
        p25_p75 = f"{s.p25:,.0f} - {s.p75:,.0f} {s.currency}"
    else:
        p25_p75 = f"Not enough disclosed pay data (n={s.usable_count})"
    lines.append(f"| P25-P75 | {p25_p75} |")
    lines.append(f"| Pay disclosure | {s.disclosure_rate:.0%} ({s.disclosed_count}/{d.relevant_postings}) |")
    lines.append("")

    # Insights
    lines.append("## Insights")
    for ins in brief.insights:
        lines.append(
            f"- **[{ins.confidence.value} · n={ins.supporting_postings}]** {ins.statement}"
        )
    lines.append("")

    # Recommendations
    rec = brief.recommendations
    lines.append("## Recommendations")
    lines.append(f"- **Suggested job title:** {rec.job_title}")
    if rec.salary_band is not None:
        sb = rec.salary_band
        lines.append(
            f"- **Salary band:** {sb.low:,.0f} - {sb.high:,.0f} {sb.currency}/{sb.period} ({sb.basis})"
        )
    else:
        lines.append(f"- **Salary band:** {rec.salary_note or 'Insufficient disclosed pay data.'}")
    skills_str = ", ".join(rec.top_skills) if rec.top_skills else "None identified in snippets"
    lines.append(f"- **Top skills to lead JD:** {skills_str}")
    lines.append("")

    # Top skills
    lines.append("## Top skills")
    if brief.metrics.skills.skills:
        lines.append("| Skill | Postings | Share |")
        lines.append("|---|---|---|")
        for st in brief.metrics.skills.skills:
            lines.append(f"| {_escape_md_cell(st.name)} | {st.count} | {st.share:.0%} |")
    else:
        lines.append("No skills extracted from the analysed postings.")
    lines.append("")

    # Top employers
    lines.append("## Top employers")
    if d.top_employers:
        lines.append("| Employer | Postings |")
        lines.append("|---|---|")
        for emp in d.top_employers:
            lines.append(f"| {_escape_md_cell(emp.name)} | {emp.count} |")
    else:
        lines.append("No named employers in the analysed postings.")
    lines.append("")

    # Run notes
    rn = brief.run_notes
    lines.append("## Run notes")
    lines.append(f"- **Postings analysed:** {rn.postings_analysed}")
    if rn.questions_and_answers:
        lines.append("- **Clarifications:**")
        for qa in rn.questions_and_answers:
            lines.append(f"  - R{qa.round}: {qa.question} -> {qa.answer}")
    else:
        lines.append("- **Clarifications:** None")
    if rn.search_attempts:
        lines.append("- **Searches:**")
        for sa in rn.search_attempts:
            lines.append(
                f"  - Attempt {sa.attempt} ({sa.change}): {', '.join(sa.queries)} -> {sa.cumulative_relevant} relevant"
            )
    if rn.assumptions:
        lines.append(f"- **Assumptions:** {'; '.join(rn.assumptions)}")
    if rn.limitations:
        lines.append(f"- **Limitations:** {'; '.join(rn.limitations)}")
    if rn.errors:
        lines.append(f"- **Errors:** {'; '.join(rn.errors)}")
    lines.append("")

    # Evidence (up to 25 linked postings)
    lines.append("## Evidence")
    if brief.evidence:
        for ev in brief.evidence[:25]:
            safe_url = _safe_http_url(ev.url)
            title = _escape_md_cell(ev.title)
            comp = _escape_md_cell(ev.company or "Unnamed employer")
            if safe_url:
                lines.append(f"- [{title}]({safe_url}) — {comp}, {_escape_md_cell(ev.location)}")
            else:
                lines.append(f"- {title} — {comp}, {_escape_md_cell(ev.location)}")
    else:
        lines.append("No evidence postings available.")
    lines.append("")
    lines.append("Data: The Adzuna API")
    return "\n".join(lines)
