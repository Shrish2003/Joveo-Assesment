"""Clarification and request assessment nodes (AGENT_WORKFLOW.md §§2, 4, 10)."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from talent_scout.config import MAX_CLARIFICATION_ROUNDS, SUPPORTED_COUNTRIES
from talent_scout.graph.state import ScoutState
from talent_scout.integrations.llm import structured
from talent_scout.logging_setup import redact_secrets
from talent_scout.prompts import CLARITY_SYSTEM
from talent_scout.schemas.request import (
    QA,
    ClarificationQuestion,
    ClarificationRequest,
    ClarificationResponse,
    ClarityAssessment,
    HiringRequest,
    NormalizedRequest,
)

logger = logging.getLogger(__name__)


_VAGUE_ANSWERS: frozenset[str] = frozenset(
    {
        "",
        "(no answer)",
        "any",
        "not sure",
        "unsure",
        "unknown",
        "none",
        "n/a",
        "na",
        "don't know",
        "dont know",
        "no preference",
    }
)

_COUNTRY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "in": ("india", "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "chennai"),
    "gb": ("united kingdom", "uk", "britain", "england", "london", "manchester", "birmingham"),
    "de": ("germany", "deutschland", "berlin", "munich", "frankfurt", "hamburg"),
    "ca": ("canada", "toronto", "vancouver", "montreal", "ottawa"),
    "au": ("australia", "sydney", "melbourne", "brisbane", "perth"),
    "nz": ("new zealand", "auckland", "wellington"),
    "sg": ("singapore",),
    "fr": ("france", "paris", "lyon"),
    "nl": ("netherlands", "holland", "amsterdam", "rotterdam"),
    "ch": ("switzerland", "zurich", "geneva"),
    "at": ("austria", "vienna"),
    "be": ("belgium", "brussels"),
    "es": ("spain", "madrid", "barcelona"),
    "it": ("italy", "milan", "rome"),
    "pl": ("poland", "warsaw", "krakow"),
    "br": ("brazil", "brasil", "sao paulo", "rio"),
    "mx": ("mexico", "mexico city", "guadalajara"),
    "za": ("south africa", "johannesburg", "cape town"),
    "us": ("united states", "usa", "us", "texas", "austin", "new york", "california", "seattle"),
}


def _infer_country_code(location: str) -> str:
    """Infer a supported ISO alpha-2 country code from a location string."""
    loc_lower = f" {location.lower()} "
    for code, keywords in _COUNTRY_KEYWORDS.items():
        if any(f" {kw} " in loc_lower or kw in loc_lower.replace(",", " ") for kw in keywords):
            if code in SUPPORTED_COUNTRIES:
                return code
    tail = location.strip().rsplit(",", 1)[-1].strip().lower()
    if tail in SUPPORTED_COUNTRIES:
        return tail
    return "us"


def _fallback_normalized(request: HiringRequest, qa_log: list[QA]) -> NormalizedRequest | None:
    """Build a best-effort NormalizedRequest after max clarification rounds if possible."""
    role = request.role.strip()
    location = request.location.strip()
    for entry in qa_log:
        ans = entry.answer.strip()
        if ans.lower() in _VAGUE_ANSWERS:
            continue
        q_lower = entry.question.lower()
        if any(tok in q_lower for tok in ("city", "location", "where", "country", "state", "region")):
            location = ans
        elif any(tok in q_lower for tok in ("role", "engineer", "title", "kind", "type", "position", "job")):
            if not role or len(role.split()) == 1:
                role = f"{ans} {role}".strip() if role and ans.lower() not in role.lower() else ans

    if len(role) < 2 or not location:
        return None

    return NormalizedRequest(
        role_title=role,
        city=location.split(",")[0].strip(),
        country_code=_infer_country_code(location),
        location_label=location,
        seniority=request.seniority,
        work_mode=request.work_mode,
    )


def assess_request(state: ScoutState, *, llm: Any = None) -> dict[str, Any]:
    """Read `request`, `qa_log`, `clarification_round`; write `normalized`, `pending_questions`, `assumptions`, or `failure`."""
    request = state["request"]
    if not request.role.strip() and not request.location.strip():
        return {"failure": "Hiring request must include at least a target job role or location."}

    qa_log = state.get("qa_log", [])
    current_round = state.get("clarification_round", 0)
    prompt_round = min(current_round + 1, MAX_CLARIFICATION_ROUNDS)

    payload = {
        "request": request.model_dump(mode="json"),
        "previous_qa": [q.model_dump(mode="json") for q in qa_log],
        "clarification_round": current_round,
    }
    messages = [
        SystemMessage(content=CLARITY_SYSTEM.format(round=prompt_round)),
        HumanMessage(content=json.dumps(payload)),
    ]

    try:
        assessment: ClarityAssessment = structured(ClarityAssessment, llm=llm).invoke(messages)
    except Exception as exc:  # noqa: BLE001
        logger.error("Clarity assessment LLM failed: %s", redact_secrets(str(exc)))
        return {"failure": f"Unable to assess hiring request clarity: {redact_secrets(str(exc))}"}

    if assessment.is_clear and assessment.normalized is not None:
        norm = assessment.normalized
        code = norm.country_code.strip().lower()
        if code not in SUPPORTED_COUNTRIES:
            return {
                "failure": (
                    f"Unsupported country '{norm.country_code}'. "
                    f"Supported codes: {', '.join(sorted(SUPPORTED_COUNTRIES))}."
                )
            }
        norm = norm.model_copy(update={"country_code": code})
        return {
            "normalized": norm,
            "pending_questions": [],
            "assumptions": list(assessment.assumptions),
        }

    # Max clarification rounds reached: proceed with best-effort values or fail clearly.
    if current_round >= MAX_CLARIFICATION_ROUNDS:
        fallback_norm = _fallback_normalized(request, qa_log)
        if fallback_norm is None:
            return {
                "failure": "Could not determine a specific role and supported location after clarification."
            }
        return {
            "normalized": fallback_norm,
            "pending_questions": [],
            "assumptions": [
                *assessment.assumptions,
                f"Proceeded after {MAX_CLARIFICATION_ROUNDS} clarification rounds using best available role/location.",
            ],
        }

    questions: list[ClarificationQuestion] = list(assessment.questions[:3])
    return {
        "pending_questions": questions,
        "assumptions": list(assessment.assumptions),
    }


def ask_clarification(state: ScoutState) -> dict[str, Any]:
    """Pause with `interrupt()` for `pending_questions`; write `qa_log`, `clarification_round`, and clear `pending_questions`."""
    questions = state["pending_questions"]
    next_round = state.get("clarification_round", 0) + 1
    req = ClarificationRequest(round=next_round, questions=questions)

    # No LLM/API call or state mutation before interrupt() — node re-runs from top on resume.
    raw_resume = interrupt(req.model_dump())

    answers: dict[str, str] = {}
    if isinstance(raw_resume, ClarificationResponse):
        answers = raw_resume.answers
    elif isinstance(raw_resume, dict):
        try:
            answers = ClarificationResponse.model_validate(raw_resume).answers
        except Exception:  # noqa: BLE001 - never raise on user resume input
            raw_answers = raw_resume.get("answers")
            if isinstance(raw_answers, dict):
                answers = {str(k): str(v) for k, v in raw_answers.items()}

    qa_entries: list[QA] = []
    for q in questions:
        raw_ans = answers.get(q.id, "")
        clean_ans = " ".join(str(raw_ans).split()) if raw_ans is not None else ""
        qa_entries.append(
            QA(
                round=next_round,
                question=q.question,
                answer=clean_ans or "(no answer)",
            )
        )

    return {
        "qa_log": qa_entries,
        "clarification_round": next_round,
        "pending_questions": [],
    }
