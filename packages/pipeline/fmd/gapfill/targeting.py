"""Deterministic targeting helpers for the gap-fill planner.

An off-target query returns another programme's syllabus and burns the gap's
whole step budget, so the planner is anchored on registry data: the programme
label from ``config/programmes.yaml``, the field's own words and the
institution. Nothing here calls a model or the network.
"""

from __future__ import annotations

import re
from typing import Any

#: Tokens too generic to say a held document can carry a field: they appear on
#: every syllabus page and would trigger a re-extraction for any gap.
KEYWORD_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "of",
        "total",
        "per",
        "name",
        "count",
        "status",
        "programme",
        "program",
        "course",
        "document",
        "field",
        "other",
        "this",
    }
)


def anchor_query(*, programme: str | None, field: str | None, institution: str | None) -> str:
    """The programme + field + institution phrase every query is anchored on.

    Generic words ("syllabus", "pdf") alone return other programmes' documents;
    the anchor keeps a query on this programme at this institution.
    """
    parts = [
        str(part).strip() for part in (programme, field, institution) if part and str(part).strip()
    ]
    return " ".join(parts)


def programme_anchor(programmes: Any) -> str:
    """The programme phrase from the registry's own taxonomy.

    The first country label naming the target field wins (India's
    ``B.Sc. Medical Laboratory Technology``); the definition's target field is
    the fallback when no taxonomy label names it.
    """
    definition = getattr(programmes, "definition", None)
    target = str(getattr(definition, "target_field", "") or "").replace("_", " ").strip()
    if not target:
        return ""
    wanted = target.lower()
    blocks = [*getattr(programmes, "countries", {}).values(), getattr(programmes, "default", None)]
    for block in blocks:
        for group in getattr(block, "aliases", None) or []:
            label = str(group.get("label") or "").strip()
            if label and wanted in label.lower():
                return label
    return target.title()


def field_keywords(field: str, predicate: str | None) -> tuple[str, ...]:
    """Distinctive words of a field, for the held-document plausibility check."""
    tokens = re.split(r"[._\s]+", f"{field} {predicate or ''}".lower())
    found: list[str] = []
    for token in tokens:
        token = token.strip()
        if len(token) < 3 or token in KEYWORD_STOPWORDS or token.isdigit():
            continue
        if token not in found:
            found.append(token)
        if token.endswith("s") and len(token) > 4:
            singular = token[:-1]
            if singular not in found:
                found.append(singular)
    return tuple(found)


def contains_any(text: str, needles: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(needle in lowered for needle in needles)


#: A value shape, as opposed to a mention: currency/amount/percent/date or a
#: bare number token near the keyword. A heading that merely names the field
#: ("Fee Structure") carries no value and must not burn a re-extraction.
_VALUE_SHAPE = re.compile(
    r"(?:₹|\brs\.?\b|\binr\b|\$|€|£|%|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:lakhs?|crores?|millions?|billions?|years?|months?|weeks?|days?|hours?|seats?|students?|members?)\b"
    r"|\b(?:19|20)\d\d\b|\b\d+\b|(?-i:[A-E][+\-]))",
    re.IGNORECASE,
)

#: Characters either side of a keyword hit searched for a value shape.
_SHAPE_WINDOW_CHARS = 180


def has_field_shape(text: str, field: str, predicate: str | None) -> bool:
    """Positive field-shape match: a distinctive keyword *with a value near it*.

    The old any-token precheck consumed a re-extraction request whenever one
    field word appeared anywhere in the held document (CR-67): a syllabus
    table of contents naming "fee structure" once, with no fee anywhere,
    short-circuited the search path. Now a keyword hit only counts when a
    value-shaped token sits within ``_SHAPE_WINDOW_CHARS`` of it.
    """
    keywords = field_keywords(field, predicate)
    if not keywords or not text:
        return False
    lowered = text.lower()
    for keyword in keywords:
        start = 0
        while True:
            index = lowered.find(keyword, start)
            if index < 0:
                break
            lo = max(0, index - _SHAPE_WINDOW_CHARS)
            hi = min(len(text), index + len(keyword) + _SHAPE_WINDOW_CHARS)
            if _VALUE_SHAPE.search(text[lo:hi]):
                return True
            start = index + len(keyword)
    return False


__all__ = [
    "KEYWORD_STOPWORDS",
    "anchor_query",
    "contains_any",
    "field_keywords",
    "has_field_shape",
    "programme_anchor",
]
