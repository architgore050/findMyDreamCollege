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


__all__ = [
    "KEYWORD_STOPWORDS",
    "anchor_query",
    "contains_any",
    "field_keywords",
    "programme_anchor",
]
