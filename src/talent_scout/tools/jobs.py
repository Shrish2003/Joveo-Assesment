"""LangChain tool for searching live job postings via Adzuna (API §2)."""

from __future__ import annotations

from langchain_core.tools import tool

from talent_scout.config import MAX_LOCATION_CHARS, MAX_ROLE_CHARS
from talent_scout.integrations.adzuna import get_adzuna_client
from talent_scout.schemas.posting import SearchResult


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    country_code: str,
    where: str = "",
    distance_km: int = 25,
    max_days_old: int = 30,
    pages: int = 1,
) -> tuple[str, SearchResult]:
    """Search live job ads. 'what' is a job title, 'where' a city or region.
    pages: 1-3 pages of 50 results."""
    clean_what = " ".join(what.split())[:MAX_ROLE_CHARS]
    clean_country = country_code.strip().lower()
    clean_where = " ".join(where.split())[:MAX_LOCATION_CHARS]
    clamped_distance = max(0, min(300, distance_km))
    clamped_days = max(1, min(90, max_days_old))
    clamped_pages = max(1, min(3, pages))

    if not clean_what:
        err_result = SearchResult(query="", error="http_error")
        return ("Search failed: job title 'what' cannot be empty.", err_result)

    result = get_adzuna_client().search(
        what=clean_what,
        country_code=clean_country,
        where=clean_where,
        distance_km=clamped_distance,
        max_days_old=clamped_days,
        pages=clamped_pages,
    )

    if result.error and not result.postings:
        return (
            f"Search '{clean_what}' ({clean_country}) failed with error={result.error}.",
            result,
        )

    sample_titles = ", ".join(p.title for p in result.postings[:5])
    location_label = clean_where or clean_country.upper()
    summary = (
        f"Search '{clean_what}' in {location_label}: "
        f"{len(result.postings)} postings returned (API total={result.api_total})."
    )
    if sample_titles:
        summary += f" Sample titles: {sample_titles}."
    if result.error:
        summary += f" Partial error: {result.error}."

    return (summary, result)
