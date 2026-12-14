"""Unit tests for Adzuna client and search_jobs tool (T-02 and T-03, offline/mocked)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest
import respx

from talent_scout.config import Settings
from talent_scout.integrations.adzuna import AdzunaClient, RateLimiter, map_adzuna_posting
from talent_scout.logging_setup import SecretRedactingFilter
from talent_scout.schemas.posting import SearchResult
from talent_scout.tools import jobs as jobs_tool_module
from talent_scout.tools.jobs import search_jobs

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _test_settings(**overrides) -> Settings:
    defaults = dict(
        ADZUNA_APP_ID="secret_test_app_id",
        ADZUNA_APP_KEY="secret_test_app_key",
        GOOGLE_API_KEY="secret_test_google_key",
        ADZUNA_MAX_PER_MINUTE=100,
        ADZUNA_MAX_PER_DAY=500,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_t02_mapping_on_saved_fixtures() -> None:
    """T-02: map real IN and US fixtures; verify predicted flag, HTML cleaning, and fields."""
    in_payload = json.loads((FIXTURES_DIR / "adzuna_in.json").read_text(encoding="utf-8"))
    us_payload = json.loads((FIXTURES_DIR / "adzuna_us.json").read_text(encoding="utf-8"))

    in_postings = [
        p for item in in_payload["results"] if (p := map_adzuna_posting(item, "data analyst")) is not None
    ]
    us_postings = [
        p for item in us_payload["results"] if (p := map_adzuna_posting(item, "software engineer")) is not None
    ]

    assert len(in_postings) == len(in_payload["results"])
    assert len(us_postings) == len(us_payload["results"])
    assert all(p.id and p.title for p in in_postings)
    assert any(p.salary_is_predicted is True for p in us_postings)
    assert any(p.salary_is_predicted is False for p in us_postings)


def test_t02_mapping_skips_bad_records_and_normalizes_salary() -> None:
    """T-02: bad records skipped; HTML stripped; swapped salaries corrected; missing predicted -> None."""
    assert map_adzuna_posting({"title": "No ID"}, "q") is None
    assert map_adzuna_posting({"id": "1", "title": "   "}, "q") is None

    p = map_adzuna_posting(
        {
            "id": 999,
            "title": "<b>Senior &amp; Lead</b>   Data Analyst",
            "description": "<p>SQL &amp; Python</p>",
            "company": {"display_name": "Acme &amp; Co"},
            "location": {"display_name": "Austin, TX", "area": ["US", "Texas", "Austin"]},
            "created": "2026-12-12T10:00:00Z",
            "salary_min": 140000,
            "salary_max": 110000,
            "salary_is_predicted": "unknown",
        },
        query="data analyst",
    )
    assert p is not None
    assert p.id == "999"
    assert p.title == "Senior & Lead Data Analyst"
    assert p.description == "SQL & Python"
    assert p.company == "Acme & Co"
    assert p.salary_min == 110000.0
    assert p.salary_max == 140000.0
    assert p.salary_is_predicted is None


def test_aud012_clean_text_preserves_escaped_comparisons_and_strips_tags() -> None:
    """AUD-012: strip HTML tags before unescaping so &lt; ... &gt; comparisons are preserved."""
    p = map_adzuna_posting(
        {
            "id": "1001",
            "title": "<b>Data Analyst</b> &amp; BI",
            "description": "<p>Requires &lt; 5 years exp and &gt; 2 projects; Python &amp; SQL</p>",
        },
        query="data analyst",
    )
    assert p is not None
    assert p.title == "Data Analyst & BI"
    assert p.description == "Requires < 5 years exp and > 2 projects; Python & SQL"


@respx.mock
def test_t02_pagination_and_caching() -> None:
    """T-02: multi-page fetch stops on short page and caches identical requests."""
    p1_items = [{"id": f"id-{i}", "title": f"Analyst {i}"} for i in range(50)]
    p2_items = [{"id": "id-50", "title": "Analyst 50"}]

    r1 = respx.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
        return_value=httpx.Response(200, json={"count": 51, "results": p1_items})
    )
    r2 = respx.get("https://api.adzuna.com/v1/api/jobs/in/search/2").mock(
        return_value=httpx.Response(200, json={"count": 51, "results": p2_items})
    )

    client = AdzunaClient(settings=_test_settings())
    res = client.search("data analyst", "in", where="Bangalore", pages=3)
    assert res.error is None
    assert res.api_total == 51
    assert len(res.postings) == 51
    assert r1.call_count == 1
    assert r2.call_count == 1

    # Second identical call hits in-memory cache (no new HTTP calls)
    res_cached = client.search("data analyst", "in", where="Bangalore", pages=3)
    assert len(res_cached.postings) == 51
    assert r1.call_count == 1
    assert r2.call_count == 1


@respx.mock
def test_t02_empty_results() -> None:
    """T-02: healthy empty response returns empty postings with no error."""
    respx.get("https://api.adzuna.com/v1/api/jobs/gb/search/1").mock(
        return_value=httpx.Response(200, json={"count": 0, "results": []})
    )
    client = AdzunaClient(settings=_test_settings())
    res = client.search("obscure role", "gb")
    assert res.error is None
    assert res.postings == []
    assert res.api_total == 0


def test_t03_missing_credentials_and_unsupported_country() -> None:
    """T-03: missing/placeholder credentials return auth error without HTTP calls."""
    client = AdzunaClient(settings=_test_settings(ADZUNA_APP_ID="your_adzuna_app_id_here"))
    res = client.search("data analyst", "in")
    assert res.error == "auth"
    assert res.postings == []

    bad_country = AdzunaClient(settings=_test_settings()).search("data analyst", "zz")
    assert bad_country.error == "http_error"


@respx.mock
def test_t03_429_then_200_retries_and_no_secret_in_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """T-03: 429 retries with Retry-After then succeeds; logs never contain credentials."""
    monkeypatch.setattr("time.sleep", lambda _: None)
    route = respx.get("https://api.adzuna.com/v1/api/jobs/us/search/1").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "1"}),
            httpx.Response(200, json={"count": 1, "results": [{"id": "1", "title": "Engineer"}]}),
        ]
    )

    caplog.set_level(logging.WARNING)
    client = AdzunaClient(settings=_test_settings())
    res = client.search("software engineer", "us", where="Austin")
    assert res.error is None
    assert len(res.postings) == 1
    assert route.call_count == 2
    assert "secret_test_app_id" not in caplog.text
    assert "secret_test_app_key" not in caplog.text


@respx.mock
def test_t03_timeout_500_401_and_invalid_json(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """T-03: timeout x3, 500 x3, 401 (no retry), 400 (no retry), invalid JSON."""
    monkeypatch.setattr("time.sleep", lambda _: None)
    redactor = SecretRedactingFilter(("secret_test_app_id", "secret_test_app_key"))
    caplog.handler.addFilter(redactor)
    caplog.set_level(logging.WARNING)

    url = "https://api.adzuna.com/v1/api/jobs/in/search/1"
    client = AdzunaClient(settings=_test_settings())

    # Timeout x3
    timeout_route = respx.get(url, params__contains={"what": "role1"}).mock(
        side_effect=httpx.ReadTimeout("timed out")
    )
    res_to = client.search("role1", "in")
    assert res_to.error == "timeout"
    assert timeout_route.call_count == 3

    # 500 x3
    err500_route = respx.get(url, params__contains={"what": "role2"}).mock(
        return_value=httpx.Response(500)
    )
    res_500 = client.search("role2", "in")
    assert res_500.error == "http_error"
    assert err500_route.call_count == 3

    # 401 (no retry)
    err401_route = respx.get(url, params__contains={"what": "role3"}).mock(
        return_value=httpx.Response(401)
    )
    res_401 = client.search("role3", "in")
    assert res_401.error == "auth"
    assert err401_route.call_count == 1

    # 400 (no retry)
    err400_route = respx.get(url, params__contains={"what": "role4"}).mock(
        return_value=httpx.Response(400)
    )
    res_400 = client.search("role4", "in")
    assert res_400.error == "http_error"
    assert err400_route.call_count == 1

    # Invalid JSON
    respx.get(url, params__contains={"what": "role5"}).mock(
        return_value=httpx.Response(200, text="not-json")
    )
    res_bad_json = client.search("role5", "in")
    assert res_bad_json.error == "bad_response"

    assert "secret_test_app_id" not in caplog.text
    assert "secret_test_app_key" not in caplog.text


def test_t03_daily_rate_limiter_cap() -> None:
    """T-03: daily rate limiter blocks when quota exhausted."""
    limiter = RateLimiter(max_per_minute=10, max_per_day=2)
    assert limiter.acquire() is True
    assert limiter.acquire() is True
    assert limiter.acquire() is False


@respx.mock
def test_t03_search_jobs_tool_contract_and_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-03: @tool search_jobs returns content_and_artifact ToolMessage, clamps args, handles errors."""
    client = AdzunaClient(settings=_test_settings())
    monkeypatch.setattr(jobs_tool_module, "get_adzuna_client", lambda: client)

    route = respx.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
        return_value=httpx.Response(
            200,
            json={"count": 12, "results": [{"id": "10", "title": "Data Analyst"}]},
        )
    )

    tool_msg = search_jobs.invoke(
        {
            "type": "tool_call",
            "id": "call-1",
            "name": "search_jobs",
            "args": {
                "what": "  Data   Analyst ",
                "country_code": "IN",
                "where": "Bangalore",
                "distance_km": 999,
                "max_days_old": 365,
                "pages": 10,
            },
        }
    )
    assert "1 postings returned" in tool_msg.content
    assert isinstance(tool_msg.artifact, SearchResult)
    assert len(tool_msg.artifact.postings) == 1
    req_params = dict(route.calls[0].request.url.params)
    assert req_params["distance"] == "300"
    assert req_params["max_days_old"] == "90"

    # Empty title returns clean error without raising
    empty_msg = search_jobs.invoke(
        {
            "type": "tool_call",
            "id": "call-2",
            "name": "search_jobs",
            "args": {"what": "   ", "country_code": "in"},
        }
    )
    assert "cannot be empty" in empty_msg.content
    assert empty_msg.artifact.error == "http_error"


@respx.mock
def test_mta008_429_retry_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    """MTA-008: repeated HTTP 429 exhausts ADZUNA_MAX_ATTEMPTS (3) and returns rate_limited."""
    monkeypatch.setattr("talent_scout.integrations.adzuna.time.sleep", lambda _s: None)
    route = respx.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
        return_value=httpx.Response(429, headers={"Retry-After": "1"})
    )
    client = AdzunaClient(settings=_test_settings())
    res = client.search(country_code="in", what="Data Analyst", where="Bangalore", pages=1)
    assert len(route.calls) == 3
    assert res.error == "rate_limited"
    assert res.postings == []
