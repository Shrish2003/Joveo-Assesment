"""Search plan schemas (INPUT_OUTPUT_SCHEMAS.md §2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PlanDraft(BaseModel):
    """LLM structured output."""

    title_variants: list[str] = Field(min_length=1, max_length=5)
    broader_titles: list[str] = Field(default_factory=list, max_length=4)
    exclude_terms: list[str] = Field(default_factory=list, max_length=8)
    broader_where: str = Field("", description="State/region; empty = whole country")


class SearchPlan(BaseModel):
    """Complete search parameters for fetching job postings."""

    title_variants: list[str] = Field(min_length=1, max_length=8)
    broader_titles: list[str] = Field(default_factory=list)
    exclude_terms: list[str] = Field(default_factory=list)
    country_code: str
    where: str = ""
    broader_where: str = ""
    distance_km: int = Field(25, ge=0, le=300)
    max_days_old: int = Field(30, ge=1, le=90)
    target_postings: int = Field(150, ge=30, le=500)


class PlanReviewRequest(BaseModel):
    """interrupt() payload for optional plan review."""

    type: Literal["plan_review"] = "plan_review"
    plan: SearchPlan


class PlanReviewResponse(BaseModel):
    """Command(resume=...) value for plan review."""

    action: Literal["approve", "edit"]
    plan: SearchPlan | None = None  # required when action == "edit"


class SearchAttempt(BaseModel):
    """Audit record of one search/broaden pass."""

    attempt: int  # 0 = first search, 1-2 = broadened
    queries: list[str]
    change: str  # human-readable
    cumulative_relevant: int
