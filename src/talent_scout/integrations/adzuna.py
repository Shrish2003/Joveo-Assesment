"""Adzuna Jobs API client with retries, rate limiting, caching, and JobPosting mapping."""

from __future__ import annotations

import html
import logging
import re
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from talent_scout.config import (
    ADZUNA_MAX_ATTEMPTS,
    ADZUNA_RESULTS_PER_PAGE,
    ADZUNA_TIMEOUT_SECONDS,
    SUPPORTED_COUNTRIES,
    Settings,
    get_settings,
)
from talent_scout.logging_setup import redact_secrets, sanitize_public_url
from talent_scout.schemas.posting import JobPosting, SearchResult

logger = logging.getLogger(__name__)

_ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PLACEHOLDER_PREFIXES = ("your_", "changeme", "placeholder")


class _RetryableAdzunaError(Exception):
    """Internal exception for transient Adzuna errors (429, 5xx, timeout, transport)."""

    def __init__(self, kind: str, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


class _TerminalAdzunaError(Exception):
    """Internal exception for non-retryable Adzuna errors (auth, 4xx, bad JSON)."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def _clean_text(value: Any) -> str:
    """Strip HTML tags first, then unescape HTML entities and collapse whitespace."""
    if not isinstance(value, str):
        return ""
    stripped = _HTML_TAG_RE.sub(" ", value)
    unescaped = html.unescape(stripped)
    return " ".join(unescaped.split())


def _parse_created(value: Any) -> datetime | None:
    """Parse ISO 8601 timestamp safely."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _parse_salary(value: Any) -> float | None:
    """Return positive float salary or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if num > 0 else None


def _parse_predicted(value: Any) -> bool | None:
    """Parse Adzuna salary_is_predicted flag ('1' -> True, '0' -> False, else None)."""
    if value is True or value == 1 or value == "1":
        return True
    if value is False or value == 0 or value == "0":
        return False
    return None


def map_adzuna_posting(raw: dict[str, Any], query: str) -> JobPosting | None:
    """Map one raw Adzuna result dict to JobPosting, returning None if invalid."""
    if not isinstance(raw, dict):
        return None
    raw_id = raw.get("id")
    if raw_id is None or not str(raw_id).strip():
        return None
    title = _clean_text(raw.get("title"))
    if not title:
        return None

    company_obj = raw.get("company")
    company: str | None = None
    if isinstance(company_obj, dict):
        name = _clean_text(company_obj.get("display_name"))
        company = name or None

    loc_obj = raw.get("location")
    location_label = ""
    location_area: list[str] = []
    if isinstance(loc_obj, dict):
        location_label = _clean_text(loc_obj.get("display_name"))
        raw_area = loc_obj.get("area")
        if isinstance(raw_area, list):
            location_area = [str(item) for item in raw_area if item is not None]

    salary_min = _parse_salary(raw.get("salary_min"))
    salary_max = _parse_salary(raw.get("salary_max"))
    if salary_min is not None and salary_max is not None and salary_min > salary_max:
        salary_min, salary_max = salary_max, salary_min

    contract_type = raw.get("contract_type")
    contract_time = raw.get("contract_time")

    return JobPosting(
        id=str(raw_id).strip(),
        title=title,
        company=company,
        location_label=location_label,
        location_area=location_area,
        description=_clean_text(raw.get("description")),
        created=_parse_created(raw.get("created")),
        redirect_url=sanitize_public_url(str(raw.get("redirect_url") or "")),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=_parse_predicted(raw.get("salary_is_predicted")),
        contract_type=str(contract_type) if isinstance(contract_type, str) and contract_type else None,
        contract_time=str(contract_time) if isinstance(contract_time, str) and contract_time else None,
        query=query,
    )


def _parse_retry_after(header_value: str | None) -> float | None:
    """Parse numeric Retry-After header in seconds, capped for safety."""
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    if seconds <= 0:
        return None
    return min(seconds, 30.0)


def _wait_with_retry_after(retry_state: Any) -> float:
    """Honour Retry-After if present, otherwise exponential backoff 1, 2, 4s."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, _RetryableAdzunaError) and exc.retry_after is not None:
        return exc.retry_after
    attempt = max(1, retry_state.attempt_number)
    return float(min(4, 2 ** (attempt - 1)))


class RateLimiter:
    """Thread-safe sliding-window per-minute and per-day request limiter."""

    def __init__(self, max_per_minute: int = 25, max_per_day: int = 250) -> None:
        self.max_per_minute = max_per_minute
        self.max_per_day = max_per_day
        self._minute_hits: deque[float] = deque()
        self._day_hits: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> bool:
        """Reserve one request slot; return False if daily quota is exhausted."""
        while True:
            sleep_for = 0.0
            with self._lock:
                now = time.monotonic()
                while self._day_hits and now - self._day_hits[0] >= 86400.0:
                    self._day_hits.popleft()
                while self._minute_hits and now - self._minute_hits[0] >= 60.0:
                    self._minute_hits.popleft()

                if len(self._day_hits) >= self.max_per_day:
                    return False

                if len(self._minute_hits) < self.max_per_minute:
                    self._minute_hits.append(now)
                    self._day_hits.append(now)
                    return True

                sleep_for = max(0.01, 60.0 - (now - self._minute_hits[0]))

            time.sleep(sleep_for)


class AdzunaClient:
    """HTTP client for Adzuna job search with retries, rate limit, and cache."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._http_client = http_client
        self._limiter = rate_limiter or RateLimiter(
            max_per_minute=self._settings.adzuna_max_per_minute,
            max_per_day=self._settings.adzuna_max_per_day,
        )
        self._cache: dict[tuple[str, int, tuple[tuple[str, Any], ...]], tuple[list[JobPosting], int | None]] = {}

    def clear_cache(self) -> None:
        """Clear the in-memory page cache."""
        self._cache.clear()

    def _has_valid_credentials(self) -> bool:
        app_id = self._settings.adzuna_app_id.strip()
        app_key = self._settings.adzuna_app_key.strip()
        if not app_id or not app_key:
            return False
        if app_id.lower().startswith(_PLACEHOLDER_PREFIXES):
            return False
        if app_key.lower().startswith(_PLACEHOLDER_PREFIXES):
            return False
        return True

    def _secrets(self) -> tuple[str, ...]:
        return (self._settings.adzuna_app_id, self._settings.adzuna_app_key)

    def _request_page(
        self,
        country: str,
        page: int,
        query_params: dict[str, Any],
    ) -> dict[str, Any]:
        """Fetch one JSON page from Adzuna with tenacity retries."""
        url = f"{_ADZUNA_BASE_URL}/{country}/search/{page}"
        full_params = {
            "app_id": self._settings.adzuna_app_id,
            "app_key": self._settings.adzuna_app_key,
            **query_params,
        }

        @retry(
            stop=stop_after_attempt(ADZUNA_MAX_ATTEMPTS),
            wait=_wait_with_retry_after,
            retry=retry_if_exception_type(_RetryableAdzunaError),
            reraise=True,
        )
        def _do_get() -> dict[str, Any]:
            if not self._limiter.acquire():
                raise _TerminalAdzunaError("rate_limited", "Client daily Adzuna quota reached")

            try:
                if self._http_client is not None:
                    resp = self._http_client.get(
                        url,
                        params=full_params,
                        headers={"Accept": "application/json"},
                        timeout=ADZUNA_TIMEOUT_SECONDS,
                    )
                else:
                    with httpx.Client(timeout=ADZUNA_TIMEOUT_SECONDS) as client:
                        resp = client.get(
                            url,
                            params=full_params,
                            headers={"Accept": "application/json"},
                        )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                safe_msg = redact_secrets(str(exc), self._secrets())
                logger.warning("Adzuna transport/timeout error on %s p%d: %s", country, page, safe_msg)
                raise _RetryableAdzunaError("timeout", safe_msg) from exc

            status = resp.status_code
            if status in (401, 403):
                raise _TerminalAdzunaError("auth", f"Adzuna authentication failed (HTTP {status})")
            if status == 429:
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                logger.warning("Adzuna rate limited (429) on %s p%d", country, page)
                raise _RetryableAdzunaError("rate_limited", "Adzuna HTTP 429", retry_after=retry_after)
            if 500 <= status < 600:
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                logger.warning("Adzuna server error (%d) on %s p%d", status, country, page)
                raise _RetryableAdzunaError("http_error", f"Adzuna HTTP {status}", retry_after=retry_after)
            if status >= 400:
                raise _TerminalAdzunaError("http_error", f"Adzuna HTTP {status}")

            try:
                payload = resp.json()
            except ValueError as exc:
                raise _TerminalAdzunaError("bad_response", "Adzuna returned invalid JSON") from exc

            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise _TerminalAdzunaError("bad_response", "Adzuna JSON missing 'results' list")

            return payload

        return _do_get()

    def search(
        self,
        what: str,
        country_code: str,
        where: str = "",
        distance_km: int = 25,
        max_days_old: int = 30,
        pages: int = 1,
        results_per_page: int = ADZUNA_RESULTS_PER_PAGE,
    ) -> SearchResult:
        """Search Adzuna across 1..pages, returning normalized JobPostings in SearchResult."""
        clean_what = " ".join(what.split())
        country = country_code.strip().lower()
        clean_where = " ".join(where.split())

        if not self._has_valid_credentials():
            return SearchResult(query=clean_what, error="auth")

        if country not in SUPPORTED_COUNTRIES:
            return SearchResult(query=clean_what, error="http_error")

        base_params: dict[str, Any] = {
            "what": clean_what,
            "results_per_page": results_per_page,
            "max_days_old": max_days_old,
            "sort_by": "date",
        }
        if clean_where:
            base_params["where"] = clean_where
        if distance_km > 0:
            base_params["distance"] = distance_km

        cache_params_key = tuple(sorted(base_params.items()))
        all_postings: list[JobPosting] = []
        api_total: int | None = None
        total_pages = max(1, min(3, pages))

        for page in range(1, total_pages + 1):
            cache_key = (country, page, cache_params_key)
            if cache_key in self._cache:
                page_postings, cached_total = self._cache[cache_key]
                if api_total is None:
                    api_total = cached_total
                all_postings.extend(page_postings)
                if len(page_postings) < results_per_page:
                    break
                continue

            try:
                payload = self._request_page(country, page, base_params)
            except _RetryableAdzunaError as exc:
                logger.error("Adzuna search failed after retries (%s): %s", exc.kind, exc)
                if all_postings:
                    return SearchResult(query=clean_what, postings=all_postings, api_total=api_total, error=exc.kind)
                return SearchResult(query=clean_what, error=exc.kind)
            except _TerminalAdzunaError as exc:
                logger.error("Adzuna search terminal error (%s): %s", exc.kind, exc)
                if all_postings:
                    return SearchResult(query=clean_what, postings=all_postings, api_total=api_total, error=exc.kind)
                return SearchResult(query=clean_what, error=exc.kind)

            raw_count = payload.get("count")
            page_total = int(raw_count) if isinstance(raw_count, int) else None
            if api_total is None:
                api_total = page_total

            raw_results = payload.get("results", [])
            page_postings: list[JobPosting] = []
            for item in raw_results:
                try:
                    posting = map_adzuna_posting(item, query=clean_what)
                except Exception as exc:  # noqa: BLE001 - one bad record never fails the page
                    logger.warning("Skipping malformed Adzuna record: %s", exc)
                    posting = None
                if posting is not None:
                    page_postings.append(posting)

            self._cache[cache_key] = (page_postings, page_total)
            all_postings.extend(page_postings)

            if len(raw_results) < results_per_page:
                break

        return SearchResult(query=clean_what, postings=all_postings, api_total=api_total)


_default_client: AdzunaClient | None = None


def get_adzuna_client() -> AdzunaClient:
    """Return shared default AdzunaClient instance."""
    global _default_client
    if _default_client is None:
        _default_client = AdzunaClient()
    return _default_client
