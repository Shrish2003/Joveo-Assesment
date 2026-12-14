"""Regression tests for AUD-002: URL sanitization and secret/identifier protection."""

from __future__ import annotations

import logging

from langchain_core.runnables import RunnableLambda

from talent_scout.graph.nodes.write_brief import write_brief
from talent_scout.integrations.adzuna import map_adzuna_posting
from talent_scout.logging_setup import SecretRedactingFilter, redact_secrets, sanitize_public_url
from talent_scout.schemas import (
    BriefNarrative,
    DemandMetrics,
    HiringRequest,
    MarketMetrics,
    NormalizedRequest,
    SalaryMetrics,
    SkillMetrics,
)


def test_aud002_sanitize_public_url_preserves_valid_links_and_strips_sensitive_params() -> None:
    """AUD-002: strip utm_source, app_id, app_key, key, token while keeping valid Adzuna URLs."""
    raw = (
        "https://www.adzuna.com/land/ad/12345"
        "?se=abc&utm_medium=api&utm_source=fake_app_id_99&app_key=fake_secret_key&v=xyz"
    )
    clean = sanitize_public_url(raw)
    assert "fake_app_id_99" not in clean
    assert "fake_secret_key" not in clean
    assert "utm_source" not in clean
    assert "app_key" not in clean
    assert clean.startswith("https://www.adzuna.com/land/ad/12345?")
    assert "utm_medium=api" in clean
    assert "se=abc" in clean
    assert "v=xyz" in clean

    assert sanitize_public_url("javascript:alert(1)") == ""
    assert sanitize_public_url("  https://www.adzuna.in/details/99?utm_source=id123  ") == "https://www.adzuna.in/details/99"


def test_aud002_adzuna_mapping_and_brief_outputs_strip_credentials_and_preserve_data() -> None:
    """AUD-002: mapped postings, brief.json, and brief.md never expose app_id/app_key while keeping data intact."""
    fake_id = "fake_app_id_12345"
    fake_key = "fake_app_key_67890"
    posting = map_adzuna_posting(
        {
            "id": "101",
            "title": "Data Analyst",
            "company": {"display_name": "Acme Corp"},
            "location": {"display_name": "Bangalore"},
            "description": "SQL and Python",
            "salary_min": 900000,
            "salary_max": 1200000,
            "salary_is_predicted": "0",
            "redirect_url": f"https://www.adzuna.in/details/101?utm_medium=api&utm_source={fake_id}&app_key={fake_key}",
        },
        query="data analyst",
    )
    assert posting is not None
    assert fake_id not in posting.redirect_url
    assert fake_key not in posting.redirect_url
    assert posting.redirect_url == "https://www.adzuna.in/details/101?utm_medium=api"
    assert posting.company == "Acme Corp"
    assert posting.salary_min == 900000.0

    class _LLM:
        def with_structured_output(self, _schema: type) -> RunnableLambda:
            return RunnableLambda(
                lambda _m: BriefNarrative(
                    summary="Found 1 relevant posting for Data Analyst in Bangalore.",
                    insights=[],
                    suggested_title="Data Analyst",
                )
            )

    metrics = MarketMetrics(
        demand=DemandMetrics(
            collected=1,
            duplicates_removed=0,
            relevant_postings=1,
            unique_employers=1,
            top_employers=[],
            posted_last_7_days=1,
            posted_last_30_days=1,
        ),
        salary=SalaryMetrics(
            currency="INR",
            disclosed_count=1,
            usable_count=0,
            disclosure_rate=1.0,
            predicted_excluded=0,
            ambiguous_period_excluded=1,
            implausible_excluded=0,
            sufficient=False,
        ),
        skills=SkillMetrics(skills=[], postings_analysed=1, postings_with_skills=0, coverage=0.0),
    )

    out = write_brief(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "normalized": NormalizedRequest(
                role_title="Data Analyst",
                city="Bangalore",
                country_code="in",
                location_label="Bangalore, India",
            ),
            "relevant_postings": [posting],
            "metrics": metrics,
        },
        llm=_LLM(),
    )
    brief_json = out["brief"].model_dump_json(indent=2)
    brief_md = out["brief_markdown"]
    assert fake_id not in brief_json and fake_key not in brief_json
    assert fake_id not in brief_md and fake_key not in brief_md
    assert "https://www.adzuna.in/details/101?utm_medium=api" in brief_json
    assert "https://www.adzuna.in/details/101?utm_medium=api" in brief_md


def test_aud002_logging_redacts_credentials(caplog) -> None:
    """AUD-002: logging filter redacts app_id, app_key, and Google API keys."""
    fake_id = "fake_id_abcdef"
    fake_key = "fake_key_uvwxyz"
    fake_gkey = "AIzaSyFakeTestKeyValue1234567890"
    logger = logging.getLogger("test_aud002")
    logger.addFilter(SecretRedactingFilter((fake_id, fake_key, fake_gkey)))
    with caplog.at_level(logging.WARNING, logger="test_aud002"):
        logger.warning(
            "Request failed: https://api.adzuna.com/v1/api/jobs/in/search/1?app_id=%s&app_key=%s key=%s",
            fake_id,
            fake_key,
            fake_gkey,
        )
    assert fake_id not in caplog.text
    assert fake_key not in caplog.text
    assert fake_gkey not in caplog.text
    assert "[REDACTED]" in redact_secrets(f"app_key={fake_key}")
