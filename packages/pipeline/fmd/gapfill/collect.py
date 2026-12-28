"""Turn UNKNOWN field outcomes into gaps.

The input is the *latest* extraction of each snapshot
(``extractions.structure_json.outcomes``), joined with the document/entity
context the planner needs. Nothing here invents a value: a non-``resolved``
field outcome is a question (an abstain with its reason, or a rejected claim
such as ``ambiguous``), and fields that resolved in any window of the same
extraction are not gaps at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol

from fmd.gapfill.types import Gap


class GapSource(Protocol):
    """Where gaps come from (Postgres in production, a fake in tests)."""

    def list_latest_extractions(self, limit: int) -> list[dict[str, Any]]:  # pragma: no cover
        ...


def gaps_from_extraction(
    row: Mapping[str, Any],
    *,
    outcomes: Sequence[str],
    skip_reason_codes: Iterable[str] = (),
) -> list[Gap]:
    """One extraction row -> at most one gap per UNKNOWN field.

    A field that resolved in any window is dropped: the document *does* carry
    it, so searching elsewhere would be waste. For a still-unknown field the
    first non-resolved window is representative and keeps its window index and
    abstain reason.
    """
    structure = row.get("structure_json") or {}
    if not isinstance(structure, Mapping):
        return []
    family = structure.get("family")
    raw_outcomes = structure.get("outcomes")
    if not family or not isinstance(raw_outcomes, list):
        return []
    wanted = set(outcomes)
    skipped = set(skip_reason_codes)
    resolved = {
        item.get("field")
        for item in raw_outcomes
        if isinstance(item, Mapping) and item.get("outcome") == "resolved"
    }
    seen: set[str] = set()
    gaps: list[Gap] = []
    for item in raw_outcomes:
        if not isinstance(item, Mapping):
            continue
        field = item.get("field")
        if not isinstance(field, str) or not field or field in seen or field in resolved:
            continue
        if item.get("outcome") not in wanted:
            continue
        abstain = item.get("abstain")
        abstain = abstain if isinstance(abstain, Mapping) else {}
        reason_code = abstain.get("reason_code")
        if reason_code in skipped:
            continue
        seen.add(field)
        gaps.append(
            Gap(
                snapshot_id=int(row["snapshot_id"]),
                extraction_id=int(row["extraction_id"]),
                document_id=int(row["document_id"]),
                entity_id=row.get("entity_id"),
                entity_name=row.get("entity_name"),
                url=row.get("url"),
                domain=row.get("domain"),
                document_kind=row.get("kind"),
                family=str(family),
                field=field,
                predicate=item.get("predicate"),
                outcome=str(item.get("outcome")),
                reason_code=reason_code if isinstance(reason_code, str) else None,
                reason_text=(
                    abstain.get("reason_text")
                    if isinstance(abstain.get("reason_text"), str)
                    else item.get("detail")
                ),
                window=item.get("window"),
                char_start=item.get("char_start"),
                char_end=item.get("char_end"),
            )
        )
    return gaps


def collect_gaps(
    rows: Iterable[Mapping[str, Any]],
    *,
    limit: int,
    outcomes: Sequence[str],
    skip_reason_codes: Iterable[str] = (),
    excluded: Iterable[tuple[int, str]] = (),
    due: Iterable[tuple[int, str]] = (),
) -> list[Gap]:
    """Newest extraction first, bounded by ``limit`` gaps.

    ``excluded`` holds ``(snapshot_id, field)`` pairs that must not be
    re-planned: a pending request (work is already queued for the drain), a
    failed or attempt-exhausted one (terminal), or a gap still inside its
    planning cooldown after a stall. They are never collected again, and they
    do not consume the limit, so a parked gap cannot hide a live one behind
    it.

    ``due`` holds cooled pairs whose backoff has elapsed and whose bounded
    attempts are not spent. They are collected first, each exactly once and
    flagged ``cooldown_due``, so an expired cooldown requeues deterministically
    instead of only when the pair happens to survive the newest-first limit.
    ``excluded`` still wins over ``due`` (a pending or terminal pair is never
    re-planned), and a due pair with no gap in ``rows`` is not invented.
    """
    if limit <= 0:
        return []
    terminal = set(excluded)
    due_pairs = set(due) - terminal
    ordered = sorted(rows, key=lambda row: int(row["extraction_id"]), reverse=True)
    candidates: list[Gap] = []
    for row in ordered:
        for gap in gaps_from_extraction(
            row, outcomes=outcomes, skip_reason_codes=skip_reason_codes
        ):
            if (gap.snapshot_id, gap.field) in terminal:
                continue
            candidates.append(gap)
    # Due pairs first, each exactly once; then normal gaps newest-first. A due
    # pair deep in the scan therefore still requeues within this run's limit.
    gaps: list[Gap] = []
    seen_due: set[tuple[int, str]] = set()
    for gap in candidates:
        pair = (gap.snapshot_id, gap.field)
        if pair in due_pairs and pair not in seen_due:
            gaps.append(replace(gap, cooldown_due=True))
            seen_due.add(pair)
            if len(gaps) >= limit:
                return gaps
    for gap in candidates:
        if (gap.snapshot_id, gap.field) in seen_due:
            continue
        gaps.append(gap)
        if len(gaps) >= limit:
            return gaps
    return gaps


__all__ = ["GapSource", "collect_gaps", "gaps_from_extraction"]
