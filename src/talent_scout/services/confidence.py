"""Deterministic confidence threshold rules (API_AND_DATA_SPECIFICATION.md §7)."""

from __future__ import annotations

from talent_scout.schemas.analysis import Confidence

_RANK = {Confidence.LOW: 0, Confidence.MEDIUM: 1, Confidence.HIGH: 2}


def _cap(current: Confidence, maximum: Confidence) -> Confidence:
    return current if _RANK[current] <= _RANK[maximum] else maximum


def base_confidence(n: int) -> tuple[Confidence, str]:
    """Assign base confidence from supporting posting count `n`."""
    if n >= 50:
        return Confidence.HIGH, f"n={n} >= 50 postings"
    if n >= 20:
        return Confidence.MEDIUM, f"20 <= n={n} < 50 postings"
    return Confidence.LOW, f"n={n} < 20 postings"


def demand_confidence(relevant_count: int) -> tuple[Confidence, str]:
    """Assign confidence for demand findings."""
    conf, reason = base_confidence(relevant_count)
    if relevant_count < 30:
        return Confidence.LOW, f"fewer than 30 relevant postings (n={relevant_count})"
    return conf, reason


def salary_confidence(
    usable_count: int,
    relevant_count: int,
    disclosure_rate: float,
    p25: float | None,
    median: float | None,
    p75: float | None,
) -> tuple[Confidence, str]:
    """Assign confidence for salary findings with disclosure and spread caps."""
    if relevant_count < 30:
        return Confidence.LOW, f"fewer than 30 relevant postings (n={relevant_count})"
    conf, reason = base_confidence(usable_count)
    reasons = [reason]
    if disclosure_rate < 0.20:
        conf = _cap(conf, Confidence.MEDIUM)
        reasons.append(f"disclosure rate {disclosure_rate:.0%} < 20%")
    if p25 is not None and p75 is not None and median and median > 0:
        if (p75 - p25) / median > 0.5:
            conf = _cap(conf, Confidence.MEDIUM)
            reasons.append("IQR/median > 0.5")
    return conf, "; ".join(reasons)


def skills_confidence(
    supporting_count: int,
    relevant_count: int,
    coverage: float,
    failed_batches: int,
) -> tuple[Confidence, str]:
    """Assign confidence for skill findings with coverage and batch-failure caps."""
    if relevant_count < 30:
        return Confidence.LOW, f"fewer than 30 relevant postings (n={relevant_count})"
    conf, reason = base_confidence(supporting_count)
    reasons = [reason]
    if coverage < 0.60:
        conf = _cap(conf, Confidence.MEDIUM)
        reasons.append(f"skill coverage {coverage:.0%} < 60%")
    if failed_batches > 0:
        conf = _cap(conf, Confidence.MEDIUM)
        reasons.append(f"{failed_batches} extraction batch(es) failed")
    return conf, "; ".join(reasons)
