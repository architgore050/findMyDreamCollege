"""Thin medium/affiliation surface + bounded gapfill for materialised programmes.

A programme materialised without a ``curriculum.medium`` or affiliated-
university claim carries an explicit thin reason (never a value: ``medium``
stays ``NULL``, ``affiliated_university_id`` stays ``NULL``, UNKNOWN is a
value — invariant 5) and, when a gapfill sink is wired and the run is not a
dry run, queues ONE bounded re-extraction request per missing field through
the existing ``gapfill_requests`` queue: one row per (snapshot, field),
pending dedupe, the registry attempt bound, and the existing cooldown ledger
all honoured — exactly the seats pattern on the medium/affiliation fields.
The request carries a question, never a value.

This module is deliberately separate from the seats thin/gapfill logic in
:mod:`fmd.ingest.materialise` so the two tracks merge without sharing hunks:
both consume the same sink (``gapfill_requests``/``gapfill_cooldowns`` repos
and the registry attempt bound) but own disjoint fields.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fmd.db.repositories import GapfillRequestCreate

#: Short thin-reason codes surfaced on the plan entry (``as_dict``) and
#: counted on the result. Absence of a claim is the reason; a present but
#: unresolved affiliation name is a different fact and keeps its existing
#: ``affiliated_university_unresolved`` review reason instead.
MEDIUM_THIN_REASON = "thin_no_medium_claim"
AFFILIATION_THIN_REASON = "thin_no_affiliation_claim"

#: The schema field/predicate a medium-less programme lacks. The field name
#: is the ``curriculum`` family field (``fmd.extract.schemas``); the
#: predicate is the canonical predicate the programme mapping consumes.
MEDIUM_GAP_FIELD = "medium"
MEDIUM_GAP_PREDICATE = "curriculum.medium"

#: Likewise for affiliation: both families that can carry the field declare
#: it, so the predicate follows the anchor document's family.
AFFILIATION_GAP_FIELD = "affiliated_university"
AFFILIATION_PREDICATES_BY_FAMILY = {
    "curriculum": "curriculum.affiliated_university",
    "accreditation": "accreditation.affiliated_university",
}


@dataclass(frozen=True)
class MediumAffiliationGapCounts:
    """Bounded-gapfill outcome for the medium/affiliation fields."""

    medium_queued: int = 0
    medium_skipped: int = 0
    affiliation_queued: int = 0
    affiliation_skipped: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "medium_gapfill_queued": self.medium_queued,
            "medium_gapfill_skipped": self.medium_skipped,
            "affiliation_gapfill_queued": self.affiliation_queued,
            "affiliation_gapfill_skipped": self.affiliation_skipped,
        }


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _text_value(value: Any) -> str:
    return " ".join(str(value or "").split())


def _gap_id(snapshot_id: int, extraction_id: int, field: str) -> str:
    """The gapfill stage's stable id formula (``Gap.gap_id``), windowless."""

    key = f"{snapshot_id}:{extraction_id}:{field}:None"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _anchor_for(entry: Any, claims_by_id: Mapping[int, Any], mapping: Any) -> Any | None:
    """The claim that proved this programme's name, if it carries an anchor."""

    for predicate in mapping.name_predicates:
        value = _get(entry, "field_sources", {}).get(predicate)
        if value:
            return claims_by_id.get(int(value))
    return None


def queue_medium_affiliation_gapfill(
    *,
    drafts: Sequence[Any],
    entries: Sequence[Any],
    claims: Sequence[Any],
    mapping: Any,
    requests: Any,
    cooldowns: Any | None,
    max_attempts: int,
) -> MediumAffiliationGapCounts:
    """Queue one bounded re-extraction per missing medium/affiliation field.

    Anchor: the snapshot/extraction that proved the programme's name — the
    document this institution's programme evidence came from. A request is
    queued only when that anchor's family can actually carry the field
    (``medium``: curriculum; ``affiliated_university``: curriculum or
    accreditation) and the programme is in scope: an out-of-scope programme
    cannot be scored until a human scopes it in, so chasing its medium or
    affiliation would only spend the bounded attempts. A pair inside the
    existing cooldown ledger, or already queued this run, is left alone.
    Returns the queued/skipped counts per field.
    """

    claims_by_id = {int(_get(claim, "id", 0) or 0): claim for claim in claims}
    cooled: set[tuple[int, str]] = set()
    cooled_pairs = getattr(cooldowns, "cooled_pairs", None)
    if callable(cooled_pairs):
        cooled = {(int(snapshot), str(field)) for snapshot, field in cooled_pairs()}

    medium_queued = medium_skipped = affiliation_queued = affiliation_skipped = 0
    seen: set[tuple[int, str]] = set()
    for draft, entry in zip(drafts, entries, strict=False):
        missing_medium = _get(entry, "medium") is None
        missing_affiliation = _get(entry, "affiliated_university_name") is None
        if not (missing_medium or missing_affiliation) or not _get(draft, "in_scope", True):
            continue
        anchor = _anchor_for(entry, claims_by_id, mapping)
        snapshot_id = _get(anchor, "snapshot_id") if anchor is not None else None
        extraction_id = _get(anchor, "extraction_id") if anchor is not None else None
        document_id = _get(anchor, "document_id") if anchor is not None else None
        family = (
            _text_value(_get(anchor, "extraction_family"))
            or _text_value(_get(anchor, "document_family"))
            or _text_value(_get(draft, "source_family"))
        )
        programme_name = _text_value(_get(entry, "name")) or "this programme"

        jobs: list[tuple[str, str, str, str, str]] = []
        if missing_medium and family == "curriculum":
            jobs.append(
                (
                    MEDIUM_GAP_FIELD,
                    MEDIUM_GAP_PREDICATE,
                    (
                        f"What is the medium of instruction ({MEDIUM_GAP_PREDICATE}) for "
                        f"programme {programme_name!r} at this institution? Answer only "
                        "from this document; abstain when it does not state it."
                    ),
                    MEDIUM_THIN_REASON,
                    "medium",
                )
            )
        elif missing_medium:
            medium_skipped += 1
        if missing_affiliation and family in AFFILIATION_PREDICATES_BY_FAMILY:
            predicate = AFFILIATION_PREDICATES_BY_FAMILY[family]
            jobs.append(
                (
                    AFFILIATION_GAP_FIELD,
                    predicate,
                    (
                        f"Which university is this institution affiliated to for "
                        f"programme {programme_name!r} ({predicate})? Answer only from "
                        "this document; abstain when it does not state it."
                    ),
                    AFFILIATION_THIN_REASON,
                    "affiliation",
                )
            )
        elif missing_affiliation:
            affiliation_skipped += 1

        for field_name, predicate, question, reason, kind in jobs:
            if snapshot_id is None or extraction_id is None or document_id is None:
                if kind == "medium":
                    medium_skipped += 1
                else:
                    affiliation_skipped += 1
                continue
            pair = (int(snapshot_id), field_name)
            if pair in seen or pair in cooled:
                if kind == "medium":
                    medium_skipped += 1
                else:
                    affiliation_skipped += 1
                continue
            seen.add(pair)
            record = requests.create(
                GapfillRequestCreate(
                    gap_id=_gap_id(int(snapshot_id), int(extraction_id), field_name),
                    snapshot_id=int(snapshot_id),
                    extraction_id=int(extraction_id),
                    document_id=int(document_id),
                    entity_id=int(_get(entry, "institution_id")),
                    family=family,
                    field=field_name,
                    predicate=predicate,
                    question=question,
                    hint=f"programme {programme_name!r} materialised without {kind} ({reason})",
                ),
                max_attempts=max_attempts,
            )
            if getattr(record, "queued_now", False):
                if kind == "medium":
                    medium_queued += 1
                else:
                    affiliation_queued += 1
            elif kind == "medium":
                # Already pending (or attempts spent): created once, not per cycle.
                medium_skipped += 1
            else:
                affiliation_skipped += 1
    return MediumAffiliationGapCounts(
        medium_queued=medium_queued,
        medium_skipped=medium_skipped,
        affiliation_queued=affiliation_queued,
        affiliation_skipped=affiliation_skipped,
    )


__all__ = [
    "AFFILIATION_GAP_FIELD",
    "AFFILIATION_PREDICATES_BY_FAMILY",
    "AFFILIATION_THIN_REASON",
    "MEDIUM_GAP_FIELD",
    "MEDIUM_GAP_PREDICATE",
    "MEDIUM_THIN_REASON",
    "MediumAffiliationGapCounts",
    "queue_medium_affiliation_gapfill",
]
