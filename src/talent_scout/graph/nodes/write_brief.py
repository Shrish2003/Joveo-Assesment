"""Brief assembly, narrative verification, and Markdown rendering node (WF §9)."""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.config import get_settings
from talent_scout.graph.state import ScoutState
from talent_scout.integrations.llm import structured
from talent_scout.logging_setup import redact_secrets, sanitize_public_url
from talent_scout.prompts import NARRATIVE_SYSTEM
from talent_scout.schemas.analysis import Fact, MarketMetrics, OutlookRating
from talent_scout.schemas.brief import (
    BriefNarrative,
    EvidencePosting,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.services.confidence import (
    demand_confidence,
    salary_confidence,
    skills_confidence,
)
from talent_scout.services.outlook import compute_hiring_outlook
from talent_scout.services.render import render_markdown

logger = logging.getLogger(__name__)

_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _round_sig(value: float, sig: int = 3) -> float:
    """Round a positive number to `sig` significant figures."""
    if value == 0:
        return 0.0
    digits = sig - int(math.floor(math.log10(abs(value)))) - 1
    return round(value, digits)


def _extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens (commas stripped) from prose."""
    nums: set[str] = set()
    for match in _NUMBER_RE.findall(text):
        cleaned = match.replace(",", "")
        if cleaned.endswith(".0"):
            cleaned = cleaned[:-2]
        nums.add(cleaned)
        try:
            fval = float(cleaned)
            if fval.is_integer():
                nums.add(str(int(fval)))
        except ValueError:
            pass
    return nums


def build_facts(
    metrics: MarketMetrics,
    role: str,
    location: str,
    relevant_ids: list[str] | None = None,
) -> list[Fact]:
    """Build deterministic Fact objects from MarketMetrics (LLM only phrases these)."""
    d = metrics.demand
    s = metrics.salary
    sk = metrics.skills
    facts: list[Fact] = []

    d_conf, d_reason = demand_confidence(d.relevant_postings)
    if d.relevant_postings == 0:
        vol_text = f"Found 0 relevant postings for {role} in {location}."
    else:
        vol_text = (
            f"Found {d.relevant_postings} relevant postings for {role} in {location} across "
            f"{d.unique_employers} named employers ({d.posted_last_7_days} in the last 7 days, "
            f"{d.posted_last_30_days} in the last 30 days)."
        )
    facts.append(
        Fact(
            metric_id="demand.volume",
            category="demand",
            text=vol_text,
            supporting_postings=d.relevant_postings,
            posting_ids=(
                list(relevant_ids[:50])
                if relevant_ids is not None
                else [p_id for e in d.top_employers for p_id in e.posting_ids][:50]
            ),
            confidence=d_conf,
            confidence_reason=d_reason,
        )
    )

    if d.top_employers:
        top_str = ", ".join(f"{e.name} ({e.count})" for e in d.top_employers[:3])
        facts.append(
            Fact(
                metric_id="demand.employers",
                category="demand",
                text=f"Top hiring employers include {top_str}.",
                supporting_postings=sum(e.count for e in d.top_employers[:3]),
                posting_ids=[pid for e in d.top_employers[:3] for pid in e.posting_ids],
                confidence=d_conf,
                confidence_reason=d_reason,
            )
        )

    s_conf, s_reason = salary_confidence(
        s.usable_count,
        d.relevant_postings,
        s.disclosure_rate,
        s.p25,
        s.median,
        s.p75,
    )
    if s.sufficient and s.p25 is not None and s.median is not None and s.p75 is not None:
        sal_text = (
            f"{s.disclosed_count} of {d.relevant_postings} postings ({s.disclosure_rate:.0%}) "
            f"disclose employer pay; among {s.usable_count} postings with a confirmed annual period, "
            f"pay ranges from {s.p25:,.0f} to {s.p75:,.0f} {s.currency}/year "
            f"(median {s.median:,.0f} {s.currency}/year)."
        )
    else:
        sal_text = (
            f"{s.disclosed_count} of {d.relevant_postings} postings disclose pay; "
            f"{s.usable_count} have a usable pay period; at least 5 are needed for quartiles."
        )
    facts.append(
        Fact(
            metric_id="compensation.salary",
            category="compensation",
            text=sal_text,
            supporting_postings=s.usable_count if s.sufficient else s.disclosed_count,
            posting_ids=list(s.posting_ids),
            confidence=s_conf,
            confidence_reason=s_reason,
        )
    )

    if sk.skills:
        top_sk = sk.skills[0]
        sk_conf, sk_reason = skills_confidence(
            top_sk.count,
            d.relevant_postings,
            sk.coverage,
            sk.failed_batches,
        )
        top_names = ", ".join(f"{st.name} ({st.count}, {st.share:.0%})" for st in sk.skills[:5])
        sk_text = (
            f"Skill mentions were found in {sk.postings_with_skills} of {sk.postings_analysed} "
            f"postings ({sk.coverage:.0%} coverage); top skills: {top_names}."
        )
        sk_ids = list(top_sk.posting_ids)
        sk_support = top_sk.count
    else:
        sk_conf, sk_reason = skills_confidence(0, d.relevant_postings, sk.coverage, sk.failed_batches)
        sk_text = f"No explicit skills were extracted from {sk.postings_analysed} analysed postings."
        sk_ids = []
        sk_support = 0

    facts.append(
        Fact(
            metric_id="skills.top",
            category="skills",
            text=sk_text,
            supporting_postings=sk_support,
            posting_ids=sk_ids,
            confidence=sk_conf,
            confidence_reason=sk_reason,
        )
    )
    return facts


def verify_narrative_numbers(narrative: BriefNarrative, facts: list[Fact]) -> list[str]:
    """Return any numbers in `narrative` that do not appear in `facts` (allowing rounded thousands)."""
    allowed: set[str] = set()
    for fact in facts:
        allowed.add(str(fact.supporting_postings))
        for tok in _extract_numbers(fact.text):
            allowed.add(tok)
            try:
                fval = float(tok)
                if fval >= 1000:
                    allowed.add(str(round(fval / 1000)))
                    allowed.add(str(int(fval // 1000)))
            except ValueError:
                pass

    found: set[str] = _extract_numbers(narrative.summary)
    for item in narrative.insights:
        found |= _extract_numbers(item.statement)

    return sorted(num for num in found if num not in allowed)


def build_salary_band(
    metrics: MarketMetrics,
    outlook_rating: OutlookRating,
) -> tuple[SalaryBand | None, str | None]:
    """Derive recommended salary band from usable quartiles and outlook, or explain gap."""
    s = metrics.salary
    d = metrics.demand
    if not s.sufficient or s.p25 is None or s.median is None or s.p75 is None:
        note = (
            f"{s.disclosed_count} of {d.relevant_postings} postings disclose pay; "
            f"{s.usable_count} have a usable pay period; at least 5 are needed."
        )
        return None, note

    if outlook_rating is OutlookRating.FAVOURABLE:
        raw_low, raw_high, basis = s.p25, s.median, "P25 to median (Favourable outlook)"
    elif outlook_rating is OutlookRating.HARD:
        raw_low, raw_high, basis = s.median, s.p75, "Median to P75 (Hard to fill outlook)"
    else:
        raw_low, raw_high, basis = s.p25, s.p75, "P25 to P75 (Competitive outlook)"

    return (
        SalaryBand(
            low=_round_sig(raw_low, 3),
            high=_round_sig(raw_high, 3),
            currency=s.currency,
            period="year",
            basis=basis,
        ),
        None,
    )


def _normalize_title_key(title: str) -> str:
    cleaned = re.sub(r"\s+", " ", title.strip()).rstrip(".,;:!?-–—/")
    return cleaned.casefold()


def _candidate_titles(postings: list[JobPosting], fallback_role: str) -> list[str]:
    norm_counts: Counter[str] = Counter()
    surface_counts: dict[str, Counter[str]] = {}
    for p in postings:
        raw = re.sub(r"\s+", " ", p.title.strip())
        if not raw:
            continue
        key = _normalize_title_key(raw)
        if not key:
            continue
        norm_counts[key] += 1
        surface_counts.setdefault(key, Counter())[raw] += 1

    top = [surface_counts[key].most_common(1)[0][0] for key, _cnt in norm_counts.most_common(5)]
    if fallback_role:
        fb_key = _normalize_title_key(fallback_role)
        if fb_key not in {_normalize_title_key(t) for t in top}:
            top.append(fallback_role)
    return top or [fallback_role]


def _build_limitations(metrics: MarketMetrics) -> list[str]:
    limitations = ["Adzuna descriptions are snippets (up to 500 chars); skill counts are lower bounds."]
    s = metrics.salary
    if s.predicted_excluded > 0:
        limitations.append(f"Excluded {s.predicted_excluded} Adzuna-predicted or unknown-flag salaries.")
    if s.ambiguous_period_excluded > 0:
        limitations.append(f"Excluded {s.ambiguous_period_excluded} disclosed salaries with ambiguous pay period.")
    if s.implausible_excluded > 0:
        limitations.append(f"Excluded {s.implausible_excluded} disclosed salaries outside plausibility bounds.")
    if metrics.skills.failed_batches > 0:
        limitations.append(f"{metrics.skills.failed_batches} skill-extraction batch(es) failed.")
    return limitations


def write_brief(state: ScoutState, *, llm: Any = None) -> dict[str, Any]:
    """Build Facts, Outlook, Narrative (with number verification), MarketBrief, and Markdown."""
    settings = get_settings()
    metrics = state["metrics"]
    relevant = state.get("relevant_postings", [])
    normalized = state.get("normalized")
    request = state["request"]

    role = normalized.role_title if normalized else (request.role or "Target Role")
    location = normalized.location_label if normalized else (request.location or "Target Market")
    candidate_titles = _candidate_titles(relevant, role)

    outlook, outlook_notes = compute_hiring_outlook(metrics.demand, target_postings=request.target_postings)
    facts = build_facts(metrics, role, location, relevant_ids=[p.id for p in relevant])
    facts_by_id = {f.metric_id: f for f in facts}

    all_errors = [*state.get("errors", []), *state.get("batch_errors", [])]
    unresolved_errors = [
        err for err in state.get("errors", []) if not err.startswith("fetch_agent model error:")
    ]
    status = (
        "limited_data"
        if (
            metrics.demand.relevant_postings < settings.min_relevant_postings
            or metrics.skills.failed_batches > 0
            or bool(state.get("batch_errors"))
            or bool(unresolved_errors)
        )
        else "complete"
    )

    limitations = [*_build_limitations(metrics), *outlook_notes]
    assumptions = list(state.get("assumptions", []))

    summary_text = ""
    insight_statements: dict[str, str] = {}
    suggested_title = candidate_titles[0]

    if metrics.demand.relevant_postings > 0:
        payload = {
            "role": role,
            "location": location,
            "status": status,
            "candidate_titles": candidate_titles,
            "facts": [f.model_dump(mode="json") for f in facts],
        }
        messages = [
            SystemMessage(content=NARRATIVE_SYSTEM),
            HumanMessage(content=json.dumps(payload)),
        ]
        for attempt in range(2):
            try:
                narrative: BriefNarrative = structured(BriefNarrative, llm=llm).invoke(messages)
                bad_nums = verify_narrative_numbers(narrative, facts)
                if bad_nums:
                    logger.warning("Narrative verification found unverified numbers (attempt %d): %s", attempt + 1, bad_nums)
                    if attempt == 0:
                        continue
                    limitations.append(f"Narrative fell back to deterministic templates after unverified numbers: {', '.join(bad_nums)}.")
                    break
                summary_text = narrative.summary
                for draft in narrative.insights:
                    if draft.metric_id in facts_by_id:
                        insight_statements[draft.metric_id] = draft.statement
                if any(narrative.suggested_title.lower() == c.lower() for c in candidate_titles):
                    suggested_title = narrative.suggested_title
                break
            except Exception as exc:  # noqa: BLE001 - WF §9 fallback to templates
                logger.warning("Narrative LLM failed (attempt %d): %s", attempt + 1, redact_secrets(str(exc)))
                if attempt == 1:
                    limitations.append("Narrative LLM failed; deterministic fact templates used.")

    if not summary_text:
        summary_text = " ".join(f.text for f in facts[:2])

    insights = [
        Insight(
            metric_id=f.metric_id,
            category=f.category,
            statement=insight_statements.get(f.metric_id, f.text),
            confidence=f.confidence,
            confidence_reason=f.confidence_reason,
            supporting_postings=f.supporting_postings,
            evidence_posting_ids=f.posting_ids,
        )
        for f in facts
    ]

    salary_band, salary_note = build_salary_band(metrics, outlook.rating)
    recommendations = Recommendations(
        job_title=suggested_title,
        salary_band=salary_band,
        salary_note=salary_note,
        top_skills=[s.name for s in metrics.skills.skills[:5]],
    )

    evidence = [
        EvidencePosting(
            id=p.id,
            title=p.title,
            company=p.company,
            location=p.location_label or location,
            url=sanitize_public_url(p.redirect_url),
            created=p.created,
        )
        for p in relevant[:25]
    ]

    run_notes = RunNotes(
        questions_and_answers=list(state.get("qa_log", [])),
        postings_analysed=metrics.demand.relevant_postings,
        assumptions=assumptions,
        search_attempts=list(state.get("search_attempts", [])),
        limitations=limitations,
        errors=all_errors,
        models=[settings.llm_model, settings.llm_fallback_model],
    )

    brief = MarketBrief(
        generated_at=datetime.now(timezone.utc),
        status=status,
        role=role,
        location=location,
        summary=summary_text,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        metrics=metrics,
        evidence=evidence,
        run_notes=run_notes,
    )
    markdown = render_markdown(brief)
    return {"brief": brief, "brief_markdown": markdown}
