"""Foreign exchange rate lookup via Frankfurter API (API_AND_DATA_SPECIFICATION.md §4)."""

from __future__ import annotations

import logging

import httpx

from talent_scout.schemas.analysis import FxInfo

logger = logging.getLogger(__name__)

_FRANKFURTER_URL = "https://api.frankfurter.dev/v1/latest"
_FX_CACHE: dict[tuple[str, str], FxInfo] = {}


def clear_fx_cache() -> None:
    """Clear the in-memory FX rate cache."""
    _FX_CACHE.clear()


def get_fx_rate(
    source_currency: str,
    target_currency: str,
    http_client: httpx.Client | None = None,
) -> FxInfo | None:
    """Fetch latest conversion rate from Frankfurter; return None on any failure."""
    src = source_currency.strip().upper()
    dst = target_currency.strip().upper()
    if not src or not dst or src == dst:
        return None

    cached = _FX_CACHE.get((src, dst))
    if cached is not None:
        return cached

    params = {"base": src, "symbols": dst}
    try:
        if http_client is not None:
            resp = http_client.get(_FRANKFURTER_URL, params=params, timeout=10.0)
        else:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(_FRANKFURTER_URL, params=params)
        if resp.status_code != 200:
            logger.warning("FX lookup %s->%s returned HTTP %d", src, dst, resp.status_code)
            return None
        payload = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("FX lookup %s->%s failed: %s", src, dst, exc)
        return None

    rates = payload.get("rates") if isinstance(payload, dict) else None
    rate = rates.get(dst) if isinstance(rates, dict) else None
    date_str = payload.get("date") if isinstance(payload, dict) else None
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate <= 0 or not isinstance(date_str, str):
        logger.warning("FX lookup %s->%s missing valid rate/date", src, dst)
        return None

    info = FxInfo(source_currency=src, rate=float(rate), date=date_str, provider="Frankfurter")
    _FX_CACHE[(src, dst)] = info
    return info
