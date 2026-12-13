"""Market brief schemas (INPUT_OUTPUT_SCHEMAS.md §5)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from talent_scout.schemas.analysis import Confidence, MarketMetrics, OutlookRating
from talent_scout.schemas.request import QA
from talent_scout.schemas.search import SearchAttempt


class InsightDraft(BaseModel):
    """LLM-phrased insight statement keyed to a deterministic Fact."""

    metric_id: str
    statement: str = Field(max_length=300)


class BriefNarrative(BaseModel):
    """LLM structured output."""

    summary: str = Field(max_length=700, description="2-3 sentences")
    insights: list[InsightDraft]
    suggested_title: str = Field(description="One of the candidate titles given")


class Insight(BaseModel):
    """Verified market insight with confidence and supporting posting IDs."""

    metric_id: str
    category: Literal["demand", "compensation", "skills"]
    statement: str
    confidence: Confidence
    confidence_reason: str
    supporting_postings: int
    evidence_posting_ids: list[str]


class SalaryBand(BaseModel):
    """Recommended annual salary band."""

    low: float
    high: float
    currency: str
    period: Literal["year"] = "year"
    basis: str


class Recommendations(BaseModel):
    """Actionable hiring recommendations for the CSM/client."""

    job_title: str
    salary_band: SalaryBand | None = None
    salary_note: str | None = None
    top_skills: list[str] = Field(max_length=5)


class HiringOutlook(BaseModel):
    """Deterministic advertised-demand outlook rating."""

    rating: OutlookRating
    reason: str
    confidence: Confidence


class EvidencePosting(BaseModel):
    """Source posting reference included in the brief."""

    id: str
    title: str
    company: str | None
    location: str
    url: str
    created: datetime | None


class RunNotes(BaseModel):
    """Audit trail of clarification, searches, assumptions, and limitations."""

    questions_and_answers: list[QA]
    postings_analysed: int
    assumptions: list[str]
    search_attempts: list[SearchAttempt]
    limitations: list[str]
    errors: list[str]
    models: list[str]
    data_source: str = "The Adzuna API"


class MarketBrief(BaseModel):
    """Complete structured talent market brief."""

    schema_version: str = "1.0"
    generated_at: datetime
    status: Literal["complete", "limited_data"]
    role: str
    location: str
    summary: str
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    metrics: MarketMetrics
    evidence: list[EvidencePosting]
    run_notes: RunNotes
