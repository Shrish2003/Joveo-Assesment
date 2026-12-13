"""Request and clarification schemas (INPUT_OUTPUT_SCHEMAS.md §1)."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Seniority(str, Enum):
    ANY = "any"
    ENTRY = "entry"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"


class WorkMode(str, Enum):
    ANY = "any"
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"


SUPPORTED_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}


class HiringRequest(BaseModel):
    """Raw intake. role/location may be blank; the clarity step then asks."""

    role: str = Field("", max_length=120)
    location: str = Field("", max_length=120)
    details: str | None = Field(None, max_length=1000)
    seniority: Seniority = Seniority.ANY
    work_mode: WorkMode = WorkMode.ANY
    currency: str | None = Field(None, pattern=r"^[A-Z]{3}$")
    target_postings: int = Field(150, ge=30, le=500)

    @field_validator("role", "location")
    @classmethod
    def strip(cls, v: str) -> str:
        return " ".join(v.split())


class NormalizedRequest(BaseModel):
    """Unambiguous role and location used downstream."""

    role_title: str = Field(min_length=2)
    city: str | None = None
    region: str | None = None
    country_code: str = Field(description="ISO 3166 alpha-2, lowercase")
    location_label: str
    seniority: Seniority = Seniority.ANY
    work_mode: WorkMode = WorkMode.ANY


class ClarificationQuestion(BaseModel):
    """Targeted clarification question presented to the user."""

    id: str = Field(description="q1, q2, q3")
    field: Literal["role", "location", "seniority", "work_mode", "other"]
    question: str
    options: list[str] = Field(default_factory=list, max_length=4)


class ClarityAssessment(BaseModel):
    """LLM structured output."""

    is_clear: bool
    questions: list[ClarificationQuestion] = Field(default_factory=list, max_length=3)
    normalized: NormalizedRequest | None = None
    assumptions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent(self) -> ClarityAssessment:
        if self.is_clear and (self.normalized is None or self.questions):
            raise ValueError("clear: 'normalized' required and no questions")
        if not self.is_clear and not self.questions:
            raise ValueError("unclear: 1-3 questions required")
        return self


class ClarificationRequest(BaseModel):
    """interrupt() payload, sent as model_dump()."""

    type: Literal["clarification"] = "clarification"
    round: int
    questions: list[ClarificationQuestion] = Field(min_length=1, max_length=3)


class ClarificationResponse(BaseModel):
    """Command(resume=...) value."""

    answers: dict[str, str]  # question id -> answer


class QA(BaseModel):
    """Recorded question-and-answer pair for run notes."""

    round: int
    question: str
    answer: str
