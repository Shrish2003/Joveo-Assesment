"""Analysis schemas (INPUT_OUTPUT_SCHEMAS.md §4)."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class PostingSkills(BaseModel):
    """Extracted skills for a single job posting."""

    posting_id: str
    skills: list[str] = Field(default_factory=list, max_length=15)


class BatchExtraction(BaseModel):
    """LLM structured output."""

    items: list[PostingSkills]


class Confidence(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class OutlookRating(str, Enum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD = "Hard to fill"


class EmployerCount(BaseModel):
    """Posting count and evidence IDs for one employer."""

    name: str
    count: int
    posting_ids: list[str]


class DemandMetrics(BaseModel):
    """Deterministic demand and volume metrics."""

    collected: int  # unique ids fetched
    duplicates_removed: int  # same ad under a different id
    relevant_postings: int
    api_reported_matches: int | None = None
    unique_employers: int
    top_employers: list[EmployerCount]
    posted_last_7_days: int
    posted_last_30_days: int
    median_age_days: float | None = None


class FxInfo(BaseModel):
    """Foreign exchange rate metadata applied to salary figures."""

    source_currency: str
    rate: float
    date: str
    provider: str = "Frankfurter"


class SalaryMetrics(BaseModel):
    """Deterministic salary metrics over employer-disclosed postings."""

    currency: str
    period: Literal["year"] = "year"
    disclosed_count: int  # employer-stated (E)
    usable_count: int  # U: quartile population
    disclosure_rate: float = Field(ge=0, le=1)  # E / relevant postings
    predicted_excluded: int
    ambiguous_period_excluded: int
    implausible_excluded: int
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    sufficient: bool
    fx: FxInfo | None = None
    posting_ids: list[str] = Field(default_factory=list)  # U

    @model_validator(mode="after")
    def populations_add_up(self) -> SalaryMetrics:
        parts = self.usable_count + self.ambiguous_period_excluded + self.implausible_excluded
        if parts != self.disclosed_count:
            raise ValueError("disclosed_count must equal usable + ambiguous + implausible")
        return self


class SkillStat(BaseModel):
    """Aggregated count and share for one normalized skill."""

    name: str
    count: int
    share: float = Field(ge=0, le=1)  # of postings analysed
    posting_ids: list[str]


class SkillMetrics(BaseModel):
    """Aggregated skill extraction metrics."""

    skills: list[SkillStat]  # top 15
    postings_analysed: int
    postings_with_skills: int
    coverage: float = Field(ge=0, le=1)
    failed_batches: int = 0


class MarketMetrics(BaseModel):
    """Combined demand, salary, and skill metrics."""

    demand: DemandMetrics
    salary: SalaryMetrics
    skills: SkillMetrics


class Fact(BaseModel):
    """Built by code; the LLM only phrases it."""

    metric_id: str  # demand.volume, salary.range, skills.top ...
    category: Literal["demand", "compensation", "skills"]
    text: str  # deterministic sentence, also the fallback
    supporting_postings: int
    posting_ids: list[str]
    confidence: Confidence
    confidence_reason: str
