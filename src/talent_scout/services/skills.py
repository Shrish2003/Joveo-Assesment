"""Deterministic skill normalization, hallucination filtering, and aggregation (API §5)."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from talent_scout.schemas.analysis import PostingSkills, SkillMetrics, SkillStat
from talent_scout.schemas.posting import JobPosting

_TRAILING_NOISE_RE = re.compile(r"\b(?:skills?|experience)\s*$", re.IGNORECASE)
_TRAILING_PUNCT_RE = re.compile(r"[.,;:!?]+$")
_MAX_SKILL_WORDS = 4

_GENERIC_STANDALONE_TERMS: frozenset[str] = frozenset(
    {
        "ability",
        "analyze",
        "analyzing",
        "analysing",
        "build",
        "building",
        "collaborate",
        "collaborating",
        "create",
        "creating",
        "deliver",
        "delivering",
        "design",
        "designing",
        "develop",
        "developing",
        "document",
        "documenting",
        "experience",
        "good",
        "implement",
        "implementing",
        "knowledge",
        "maintain",
        "maintaining",
        "manage",
        "managing",
        "preferred",
        "qualification",
        "qualifications",
        "required",
        "responsibilities",
        "responsibility",
        "responsible",
        "role",
        "skill",
        "skills",
        "strong",
        "support",
        "supporting",
        "team",
        "teams",
        "test",
        "testing",
        "understanding",
        "use",
        "using",
        "work",
        "working",
    }
)

_DUTY_LEAD_VERBS: frozenset[str] = frozenset(
    {
        "building",
        "collaborating",
        "creating",
        "delivering",
        "designing",
        "developing",
        "document",
        "documenting",
        "implementing",
        "maintaining",
        "managing",
        "supporting",
        "using",
        "working",
    }
)

_ALIAS_TO_CANONICAL: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgres sql": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node": "Node.js",
    "node.js": "Node.js",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "amazon web services": "AWS",
    "aws": "AWS",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "golang": "Go",
    "go": "Go",
    "sql": "SQL",
    "python": "Python",
    "docker": "Docker",
}

_CANONICAL_TO_ALIASES: dict[str, set[str]] = defaultdict(set)
for _alias, _canon in _ALIAS_TO_CANONICAL.items():
    _CANONICAL_TO_ALIASES[_canon].add(_alias)
    _CANONICAL_TO_ALIASES[_canon].add(_canon.lower())


def clean_skill_key(raw: str) -> str:
    """Normalize raw skill string for lookup and casing aggregation."""
    text = " ".join(raw.strip().split())
    text = _TRAILING_PUNCT_RE.sub("", text).strip()
    text = _TRAILING_NOISE_RE.sub("", text).strip()
    text = _TRAILING_PUNCT_RE.sub("", text).strip()
    return text


def is_non_skill_phrase(cleaned: str) -> bool:
    """Return True if `cleaned` is a generic standalone verb, filler, or duty clause."""
    if not cleaned:
        return True
    low = cleaned.lower()
    if low in _ALIAS_TO_CANONICAL:
        return False
    words = low.split()
    if len(words) > _MAX_SKILL_WORDS:
        return True
    if low in _GENERIC_STANDALONE_TERMS:
        return True
    if len(words) > 1 and words[0] in _DUTY_LEAD_VERBS:
        return True
    return False


def normalize_skill(raw: str) -> tuple[str, str]:
    """Return `(canonical_key, display_name)` for a raw skill string, or `('', '')` if rejected."""
    cleaned = clean_skill_key(raw)
    if is_non_skill_phrase(cleaned):
        return ("", "")
    low = cleaned.lower()
    if low in _ALIAS_TO_CANONICAL:
        canon = _ALIAS_TO_CANONICAL[low]
        return (canon.lower(), canon)
    return (low, cleaned)


_CASE_SENSITIVE_TERMS = frozenset({"go", "r"})


def _term_in_text(term: str, raw_text: str, text_lower: str) -> bool:
    """Check if `term` literally appears with word-boundary and Go/R case guards."""
    t = term.lower().strip()
    if not t:
        return False
    if t in _CASE_SENSITIVE_TERMS:
        upper = t.upper()
        title = t.capitalize()
        return bool(
            re.search(rf"(?<!\w)(?:{re.escape(title)}|{re.escape(upper)})(?!\w)", raw_text)
        )
    return bool(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text_lower))


def filter_hallucinated_skills(posting: JobPosting, raw_skills: list[str]) -> list[str]:
    """Keep a skill only if it (or a known alias) literally occurs in title or description."""
    raw_text = f"{posting.title} {posting.description}"
    text_lower = raw_text.lower()
    kept: list[str] = []
    for raw in raw_skills:
        canon_key, display = normalize_skill(raw)
        if not canon_key:
            continue
        candidates = {clean_skill_key(raw).lower(), canon_key}
        if display in _CANONICAL_TO_ALIASES:
            candidates |= _CANONICAL_TO_ALIASES[display]
        if any(_term_in_text(cand, raw_text, text_lower) for cand in candidates):
            kept.append(raw)
    return kept


def aggregate_skills(
    postings: list[JobPosting],
    extractions: list[PostingSkills],
    failed_batches: int = 0,
) -> SkillMetrics:
    """Aggregate normalized skills across postings, counting each skill at most once per posting."""
    by_id: dict[str, list[str]] = {}
    for item in extractions:
        if item.posting_id not in by_id:
            by_id[item.posting_id] = item.skills

    posting_ids_by_key: dict[str, list[str]] = defaultdict(list)
    casing_counts: dict[str, Counter[str]] = defaultdict(Counter)
    mapped_display: dict[str, str] = {}
    postings_with_skills = 0

    for posting in postings:
        raw_list = by_id.get(posting.id, [])
        seen_in_posting: set[str] = set()
        for raw in raw_list:
            key, display = normalize_skill(raw)
            if not key:
                continue
            if key in seen_in_posting:
                continue
            seen_in_posting.add(key)
            posting_ids_by_key[key].append(posting.id)
            if display.lower() == key and clean_skill_key(raw).lower() in _ALIAS_TO_CANONICAL:
                mapped_display[key] = display
            else:
                casing_counts[key][clean_skill_key(raw)] += 1

        if seen_in_posting:
            postings_with_skills += 1

    analysed = len(postings)
    stats: list[SkillStat] = []
    for key, pids in posting_ids_by_key.items():
        if key in mapped_display:
            name = mapped_display[key]
        else:
            name = casing_counts[key].most_common(1)[0][0]
        count = len(pids)
        share = count / analysed if analysed > 0 else 0.0
        stats.append(SkillStat(name=name, count=count, share=share, posting_ids=pids))

    stats.sort(key=lambda s: (-s.count, s.name.lower()))
    coverage = postings_with_skills / analysed if analysed > 0 else 0.0
    return SkillMetrics(
        skills=stats[:15],
        postings_analysed=analysed,
        postings_with_skills=postings_with_skills,
        coverage=coverage,
        failed_batches=failed_batches,
    )
