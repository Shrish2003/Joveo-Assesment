"""Job posting schemas (INPUT_OUTPUT_SCHEMAS.md §3)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    """Normalized job posting from Adzuna."""

    id: str
    title: str
    company: str | None = None
    location_label: str = ""
    location_area: list[str] = Field(default_factory=list)
    description: str = ""  # Adzuna returns a snippet, not the full text
    created: datetime | None = None
    redirect_url: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool | None = None  # None = source did not say
    contract_type: str | None = None
    contract_time: str | None = None
    query: str = ""


class SearchResult(BaseModel):
    """Tool artifact."""

    query: str
    postings: list[JobPosting] = Field(default_factory=list)
    api_total: int | None = None
    error: str | None = None  # rate_limited | timeout | http_error | auth | bad_response
