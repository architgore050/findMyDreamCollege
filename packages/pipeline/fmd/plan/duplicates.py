"""Byte-identical document aliases (one page crawled under several URLs).

Crawl dedupe compares bytes inside one document URL. The same page can still
land as several document rows (mirrors, query-string variants, http/https), and
each row was planned and extracted on its own - the same bytes could even be
planned as two different families. The planner treats such rows as one
canonical document with aliases:

* the canonical document is the lowest id of the group (stable across runs);
* an alias keeps the canonical's family/entity so the plan never disagrees,
  but is marked ``not_applicable`` with reason ``duplicate_of:<canonical id>``
  so it is never extracted twice;
* the alias row (and its snapshot) is never deleted: provenance from any URL
  still resolves to the same bytes.

The reason is the durable alias relation: ``documents.plan_reason`` carries
``duplicate_of:<id>`` (optionally with the planner stamp, ``|plan_v<version>``).
"""

from __future__ import annotations

#: Prefix of the plan reason written on a byte-identical alias.
DUPLICATE_REASON_PREFIX = "duplicate_of:"


def duplicate_reason(canonical_id: int) -> str:
    """The stable reason code for an alias of ``canonical_id``."""
    return f"{DUPLICATE_REASON_PREFIX}{int(canonical_id)}"


def is_duplicate_reason(reason: str | None) -> bool:
    """True when a plan reason marks an alias (stamped or not)."""
    return bool(reason) and reason.startswith(DUPLICATE_REASON_PREFIX)


def duplicate_canonical_id(reason: str | None) -> int | None:
    """The canonical document id encoded in an alias reason, or ``None``."""
    if not is_duplicate_reason(reason):
        return None
    assert reason is not None
    raw = reason[len(DUPLICATE_REASON_PREFIX) :].split("|", 1)[0]
    return int(raw) if raw.isdigit() else None


__all__ = [
    "DUPLICATE_REASON_PREFIX",
    "duplicate_canonical_id",
    "duplicate_reason",
    "is_duplicate_reason",
]
