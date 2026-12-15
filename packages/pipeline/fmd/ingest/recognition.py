"""Reconcile duplicate institution-recognition claims for one entity.

Why this exists
---------------
The UGC university inventory prints one row per university, but the payload
contains duplicate rows for the same institution with different ``status``
values (``2(f)`` and ``2(f) & 12B``; ``Section-III``, ``Section-III & 12B`` and
``2(f)``). Ingest is append-only, so every row became its own *current*
supported claim and one institution ended up with two or three contradicting
recognition claims. A reader cannot tell which one is the institution's
recognition, and a scorer that takes the first row is silently wrong.

Strength ordering (derived from the UGC Act semantics)
------------------------------------------------------
``status`` is a small vocabulary of recognition components:

* ``2(f)`` - the institution is recognised by UGC and eligible for grants.
* ``12B`` - the institution is eligible for central assistance. UGC grants
  12(B) only to institutions already covered by 2(f), so 12(B) implies 2(f).
* ``Section-III`` - the institution is a deemed university (UGC Act s.3), a
  separate institution-level recognition.

A status is ranked lexicographically over ``(12B, Section-III, 2(f))`` after
applying the 12(B) -> 2(f) implication:

=========================  =========  =====================================
status                     rank       why
=========================  =========  =====================================
``Section-III & 12B``      (1, 1, 1)  deemed university + central assistance
``2(f) & 12B`` / ``12B``    (1, 0, 1)  12(B) already implies 2(f)
``Section-III``            (0, 1, 0)  deemed university
``2(f)``                   (0, 0, 1)  grant eligibility only
=========================  =========  =====================================

A row whose status carries no known component is **not orderable**: a new UGC
vocabulary word may be the strongest one, so it is never ranked below the
others; the group goes to human review instead. Ties (``12B`` vs
``2(f) & 12B``) prefer the row that names more components, then the newer claim
id - both are deterministic.

Ambiguity
---------
Ranking only makes sense when the rows really describe one institution. If two
rows of the same entity carry institution names that normalise differently, or
two different non-null states, the entity is probably an ER merge of distinct
same-named institutions: nothing is picked and every row is flagged for review.

No data is ever deleted: losing rows keep their extraction span and are retired
with ``superseded_by`` (AGENTS.md invariant 8).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from fmd.er.normalise import normalise_name

RecognitionAction = Literal["keep", "supersede", "needs_review"]

#: Component patterns tolerate the spellings the UGC payload and the
#: accreditation documents actually print: ``2(f)``/``2f``, ``12B``/``12 (B)``,
#: ``Section-III``/``Section III``.
_COMPONENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "2f": re.compile(r"(?:(?<![\w.])2\s*\(\s*f\s*\)|(?<![\w.])2f(?![\w]))", re.IGNORECASE),
    "12b": re.compile(r"(?:(?<![\w.])12\s*\(\s*b\s*\)|(?<![\w.])12b(?![\w]))", re.IGNORECASE),
    "section3": re.compile(r"section\s*[-\u2013]?\s*(?:iii|3)\b", re.IGNORECASE),
}


def _text(value: object) -> str | None:
    text = " ".join(str(value or "").split())
    return text or None


def recognition_components(status: str | None) -> frozenset[str]:
    """Recognition components printed by ``status`` (12(B) implies 2(f))."""
    text = " ".join(str(status or "").split())
    parts = {name for name, pattern in _COMPONENT_PATTERNS.items() if pattern.search(text)}
    if "12b" in parts:
        parts.add("2f")
    return frozenset(parts)


def recognition_rank(status: str | None) -> tuple[int, int, int] | None:
    """Strength of ``status`` as ``(12B, Section-III, 2(f))``; ``None`` if unknown."""
    parts = recognition_components(status)
    if not parts:
        return None
    return (int("12b" in parts), int("section3" in parts), int("2f" in parts))


@dataclass(frozen=True)
class RecognitionRow:
    """One current claim plus the inventory row identity behind it."""

    claim_id: int
    status: str
    institution_name: str | None = None
    state: str | None = None


@dataclass(frozen=True)
class RecognitionDecision:
    """What to do with one entity's current recognition rows."""

    action: RecognitionAction
    winner_id: int | None = None
    superseded_ids: tuple[int, ...] = ()
    reason: str | None = None


def _normalised_state(value: str | None) -> str | None:
    text = _text(value)
    return text.casefold() if text else None


def identity_conflict(rows: Sequence[RecognitionRow]) -> str | None:
    """Why these rows cannot be proven to describe one institution, or ``None``."""
    states = {state for row in rows if (state := _normalised_state(row.state)) is not None}
    if len(states) > 1:
        return "state_conflict"
    names = {
        normalised
        for row in rows
        if row.institution_name and (normalised := normalise_name(row.institution_name).text)
    }
    if len(names) > 1:
        return "institution_name_conflict"
    return None


def decide_recognition(rows: Sequence[RecognitionRow]) -> RecognitionDecision:
    """Pick the strongest row, or send the entity to review instead of guessing.

    ``superseded_ids`` are the losing rows (every row except the winner); the
    caller retires them with ``superseded_by = winner_id`` and never deletes
    them.
    """
    current = list(rows)
    if len(current) < 2:
        return RecognitionDecision(action="keep")
    conflict = identity_conflict(current)
    if conflict is not None:
        return RecognitionDecision(action="needs_review", reason=conflict)
    ranked = [(recognition_rank(row.status), row) for row in current]
    if any(rank is None for rank, _ in ranked):
        # Never rank an unknown word below the known ones: it may be the
        # strongest recognition the source has started printing.
        return RecognitionDecision(action="needs_review", reason="unrecognised_status")
    winner = max(
        ranked,
        key=lambda item: (
            item[0],
            len(recognition_components(item[1].status)),
            item[1].claim_id,
        ),
    )[1]
    return RecognitionDecision(
        action="supersede",
        winner_id=winner.claim_id,
        superseded_ids=tuple(
            sorted(row.claim_id for row in current if row.claim_id != winner.claim_id)
        ),
    )


__all__ = [
    "RecognitionAction",
    "RecognitionDecision",
    "RecognitionRow",
    "decide_recognition",
    "identity_conflict",
    "recognition_components",
    "recognition_rank",
]
