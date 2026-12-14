"""Deterministic salary normalization, plausibility checks, and quartiles (API §4)."""

from __future__ import annotations

import math
import re
import statistics

from talent_scout.schemas.analysis import FxInfo, SalaryMetrics
from talent_scout.schemas.posting import JobPosting

_PLAUSIBILITY_BOUNDS: dict[str, tuple[float, float]] = {
    "USD": (15_000.0, 1_000_000.0),
    "CAD": (15_000.0, 1_000_000.0),
    "AUD": (15_000.0, 1_000_000.0),
    "GBP": (12_000.0, 800_000.0),
    "EUR": (12_000.0, 800_000.0),
    "INR": (80_000.0, 30_000_000.0),
}

_PERIOD_PATTERNS: list[tuple[str, int, re.Pattern[str]]] = [
    ("hourly", 2080, re.compile(r"(?:per\s+hour|/hr|/hour|an\s+hour|hourly)", re.IGNORECASE)),
    ("monthly", 12, re.compile(r"(?:per\s+month|/month|/mo|pcm|a\s+month|monthly)", re.IGNORECASE)),
    (
        "annual",
        1,
        re.compile(r"(?:per\s+year|per\s+annum|p\.a\.|lpa|/year|/yr|annually|a\s+year)", re.IGNORECASE),
    ),
]

_AMOUNT_NEAR_MARKER_RE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(k|lakh|lakhs|lac|lacs)?\s*"
    r"(?:(?:[-–]|\bto\b)\s*(?:[$£€₹]\s*|(?:USD|INR|GBP|EUR|CAD|AUD)\s+)?\d[\d,]*(?:\.\d+)?\s*(?:k|lakh|lakhs|lac|lacs)?\s*)?"
    r"(?:per\s+hour|/hr|/hour|an\s+hour|hourly|"
    r"per\s+month|/month|/mo|pcm|a\s+month|monthly|"
    r"per\s+year|per\s+annum|p\.a\.|lpa|/year|/yr|annually|a\s+year)",
    re.IGNORECASE,
)

_SINGLE_AMOUNT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(k|lakh|lakhs|lac|lacs)?", re.IGNORECASE)


def _parse_scaled_number(num_str: str, suffix: str | None) -> float | None:
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    if suffix:
        low = suffix.lower()
        if low == "k":
            val *= 1_000.0
        elif low in ("lakh", "lakhs", "lac", "lacs"):
            val *= 100_000.0
    return val


def _matches_salary_bound(amount: float, salary_min: float | None, salary_max: float | None) -> bool:
    for bound in (salary_min, salary_max):
        if bound is not None and math.isclose(amount, bound, rel_tol=1e-4, abs_tol=1.0):
            return True
    return False


def detect_pay_period_multiplier(
    posting: JobPosting,
    salary_period_setting: str = "unconfirmed",
) -> int | None:
    """Return annualizing multiplier (2080, 12, or 1), or None if period is ambiguous.

    Never infers period from the magnitude of the number.
    """
    text = f"{posting.title} {posting.description}"
    markers_present: set[str] = set()
    for name, _mult, pat in _PERIOD_PATTERNS:
        if pat.search(text):
            markers_present.add(name)

    matched_periods: set[int] = set()
    for match in _AMOUNT_NEAR_MARKER_RE.finditer(text):
        snippet = match.group(0)
        period_mult: int | None = None
        for _name, mult, pat in _PERIOD_PATTERNS:
            if pat.search(snippet):
                period_mult = mult
                break
        if period_mult is None:
            continue
        for num_match in _SINGLE_AMOUNT_RE.finditer(snippet):
            amt = _parse_scaled_number(num_match.group(1), num_match.group(2))
            if amt is not None and _matches_salary_bound(amt, posting.salary_min, posting.salary_max):
                matched_periods.add(period_mult)

    if len(matched_periods) == 1:
        return next(iter(matched_periods))
    if len(matched_periods) > 1 or markers_present:
        return None
    if salary_period_setting.strip().lower() == "annual":
        return 1
    return None


def _midpoint_salary(posting: JobPosting) -> float | None:
    smin = posting.salary_min
    smax = posting.salary_max
    if smin is not None and smax is not None:
        return (smin + smax) / 2.0
    return smin if smin is not None else smax


def _is_plausible(annual_value: float, currency: str) -> bool:
    bounds = _PLAUSIBILITY_BOUNDS.get(currency.upper())
    if bounds is None:
        return True
    low, high = bounds
    return low <= annual_value <= high


_EXPLICIT_CURRENCY_RE = re.compile(
    r"(?:(₹)\s*\d|(£)\s*\d|(€)\s*\d|(\$)\s*\d|\b(USD|INR|GBP|EUR|CAD|AUD)\s*\d)",
    re.IGNORECASE,
)


def _detect_explicit_currency(posting: JobPosting, src_curr: str) -> str | None:
    text = f"{posting.title} {posting.description}"
    found: set[str] = set()
    for m in _EXPLICIT_CURRENCY_RE.finditer(text):
        rs, gbp, eur, usd_sym, code = m.groups()
        if rs:
            found.add("INR")
        elif gbp:
            found.add("GBP")
        elif eur:
            found.add("EUR")
        elif usd_sym and src_curr not in {"USD", "CAD", "AUD", "NZD", "SGD"}:
            found.add("USD")
        elif code:
            found.add(code.upper())
    if len(found) == 1:
        only = next(iter(found))
        if only != src_curr:
            return only
    return None


def compute_salary_metrics(
    relevant_postings: list[JobPosting],
    source_currency: str,
    target_currency: str | None = None,
    fx: FxInfo | None = None,
    salary_period_setting: str = "unconfirmed",
) -> tuple[SalaryMetrics, list[str]]:
    """Compute SalaryMetrics over employer-disclosed postings in `relevant_postings`."""
    src_curr = source_currency.strip().upper()
    dst_curr = (target_currency or src_curr).strip().upper()
    notes: list[str] = []

    predicted_excluded = 0
    mismatched_currency = 0
    disclosed: list[JobPosting] = []
    for posting in relevant_postings:
        has_sal = posting.salary_min is not None or posting.salary_max is not None
        if not has_sal:
            continue
        if _detect_explicit_currency(posting, src_curr) is not None:
            mismatched_currency += 1
            continue
        if posting.salary_is_predicted is False:
            disclosed.append(posting)
        else:
            predicted_excluded += 1

    if mismatched_currency > 0:
        notes.append(
            f"Excluded {mismatched_currency} salary posting(s) in currencies other than {src_curr}."
        )

    ambiguous_excluded = 0
    implausible_excluded = 0
    usable_values: list[float] = []
    usable_ids: list[str] = []

    for posting in disclosed:
        mult = detect_pay_period_multiplier(posting, salary_period_setting=salary_period_setting)
        if mult is None:
            ambiguous_excluded += 1
            continue
        raw_val = _midpoint_salary(posting)
        if raw_val is None:
            ambiguous_excluded += 1
            continue
        annual_val = raw_val * mult
        if not _is_plausible(annual_val, src_curr):
            implausible_excluded += 1
            continue
        usable_values.append(annual_val)
        usable_ids.append(posting.id)

    if src_curr not in _PLAUSIBILITY_BOUNDS and usable_values:
        notes.append(f"No salary plausibility bounds applied for {src_curr}.")
    if salary_period_setting.strip().lower() == "annual" and usable_values:
        notes.append("Pay period taken from the source's annual convention.")

    applied_fx: FxInfo | None = None
    out_currency = src_curr
    if dst_curr != src_curr:
        if fx is not None and fx.source_currency.upper() == src_curr and fx.rate > 0:
            usable_values = [v * fx.rate for v in usable_values]
            out_currency = dst_curr
            applied_fx = fx
        else:
            notes.append(f"FX conversion to {dst_curr} unavailable; pay reported in {src_curr}.")

    total_relevant = len(relevant_postings)
    disclosure_rate = len(disclosed) / total_relevant if total_relevant > 0 else 0.0
    sufficient = len(usable_values) >= 5

    p25 = median = p75 = None
    if sufficient:
        q1, q2, q3 = statistics.quantiles(usable_values, n=4, method="inclusive")
        p25, median, p75 = round(q1, 2), round(q2, 2), round(q3, 2)

    metrics = SalaryMetrics(
        currency=out_currency,
        period="year",
        disclosed_count=len(disclosed),
        usable_count=len(usable_ids),
        disclosure_rate=disclosure_rate,
        predicted_excluded=predicted_excluded,
        ambiguous_period_excluded=ambiguous_excluded,
        implausible_excluded=implausible_excluded,
        p25=p25,
        median=median,
        p75=p75,
        sufficient=sufficient,
        fx=applied_fx,
        posting_ids=usable_ids,
    )
    return metrics, notes
