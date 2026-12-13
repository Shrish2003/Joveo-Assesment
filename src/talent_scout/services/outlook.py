"""Deterministic hiring outlook classification (API_AND_DATA_SPECIFICATION.md §8)."""

from __future__ import annotations

from talent_scout.schemas.analysis import Confidence, DemandMetrics, OutlookRating
from talent_scout.schemas.brief import HiringOutlook
from talent_scout.services.confidence import demand_confidence

_RANK = {Confidence.LOW: 0, Confidence.MEDIUM: 1, Confidence.HIGH: 2}


def _cap_medium(conf: Confidence) -> Confidence:
    return conf if _RANK[conf] <= _RANK[Confidence.MEDIUM] else Confidence.MEDIUM


def compute_hiring_outlook(
    demand: DemandMetrics,
    target_postings: int = 150,
) -> tuple[HiringOutlook, list[str]]:
    """Classify advertised demand into Favourable, Competitive, or Hard to fill."""
    relevant = demand.relevant_postings
    employers = demand.unique_employers
    top_share = (
        demand.top_employers[0].count / relevant
        if demand.top_employers and relevant > 0
        else 0.0
    )

    notes: list[str] = []
    if target_postings < 100:
        notes.append("Hard to fill rule could not apply because target_postings < 100.")

    if relevant < 10 or employers < 5 or top_share > 0.5:
        return (
            HiringOutlook(
                rating=OutlookRating.COMPETITIVE,
                reason=(
                    f"Too little evidence to judge ({relevant} postings, {employers} employers); "
                    "middle rating used by default. Based on job ads only."
                ),
                confidence=Confidence.LOW,
            ),
            notes,
        )

    base_conf, _ = demand_confidence(relevant)
    capped_conf = _cap_medium(base_conf)

    if relevant >= 100 and employers >= 40:
        return (
            HiringOutlook(
                rating=OutlookRating.HARD,
                reason=(
                    f"High advertised demand: {relevant} postings from {employers} employers. "
                    "Based on job ads only."
                ),
                confidence=capped_conf,
            ),
            notes,
        )

    if employers >= 15:
        return (
            HiringOutlook(
                rating=OutlookRating.COMPETITIVE,
                reason=(
                    f"{employers} employers are advertising this role. "
                    "Based on job ads only."
                ),
                confidence=capped_conf,
            ),
            notes,
        )

    return (
        HiringOutlook(
            rating=OutlookRating.FAVOURABLE,
            reason=(
                f"Limited advertised demand: {employers} employers. "
                "Based on job ads only."
            ),
            confidence=capped_conf,
        ),
        notes,
    )
