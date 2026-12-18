"""Materialise ``cost_items`` rows from supported fee claims.

A fee is a tuple, not a number: amount + printed currency + printed period
(+ the academic year when the document prints one). A claim missing any
required component is reported with a reason and writes no row - UNKNOWN is a
value, never an assumed currency or an annualised semester.

Programme attribution is explicit. A fee is attached only when the institution
has exactly one programme, because then there is one possible target; a fee
from an institution with several programmes cannot say which one it prices, so
it is refused with a reason instead of guessed onto every programme.

Every examined fee claim ends in exactly one bucket: a cost item, a context
claim (currency / period / academic year), or a skip reason. The skip reasons
are returned as stage counts so ``cost_items 0`` is always explainable.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from fmd.db.repositories import CostItemCreate

#: Amount predicate -> ``cost_items.category``. The category vocabulary is the
#: migration's CHECK list; a printed fee that fits none is ``misc``.
FEE_AMOUNT_CATEGORIES: dict[str, str] = {
    "fee.tuition": "tuition",
    "fee.hostel": "hostel",
    "fee.mess": "mess",
    "fee.mandatory": "misc",
    "fee.other": "misc",
}

#: Context claims: they qualify an amount, they are never an amount.
FEE_CONTEXT_PREDICATES: tuple[str, ...] = (
    "fee.currency",
    "fee.period",
    "fee.academic_year",
    "fee.period_note",
)

#: A printed total is a summary of other items, not a component: materialising
#: it beside them would count the same rupee twice.
FEE_AGGREGATE_PREDICATES: tuple[str, ...] = ("fee.total_first_year",)

#: Exam fees belong to the exam catalogue (``exams.fee_amount``), not to a
#: programme's cost of attendance.
EXAM_FEE_PREDICATE = "exam.fee"

COST_PREDICATES: tuple[str, ...] = (
    *FEE_AMOUNT_CATEGORIES,
    *FEE_CONTEXT_PREDICATES,
    *FEE_AGGREGATE_PREDICATES,
    EXAM_FEE_PREDICATE,
)

#: Extraction families whose outcomes answer "why no cost item": the fee family
#: and the exam family (``exam.fee``).
EXTRACTION_FAMILIES: tuple[str, ...] = ("fee_structure", "exam_notification")

#: Claim period -> the ``cost_items.period`` CHECK vocabulary. A semester fee
#: is printed but the table has no semester period; storing it as a year would
#: double or halve the truth, so it is refused with a reason instead.
COST_PERIODS: dict[str, str] = {
    "one_time": "one_time",
    "per_year": "per_year",
    "per_month": "per_month",
}

_LABELS: dict[str, str] = {
    "fee.tuition": "Tuition fee",
    "fee.hostel": "Hostel fee",
    "fee.mess": "Mess fee",
    "fee.mandatory": "Mandatory fee",
    "fee.other": "Other fee",
}

_CURRENCY = re.compile(r"^[A-Z]{3}$")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


# ------------------------------------------------------------------ claim buckets


def _rejection_reason(claim: Any) -> str:
    """The verifier's reason for a rejected claim, or the bare status."""
    notes = _get(claim, "verification_notes") or {}
    reason = notes.get("reason") if isinstance(notes, Mapping) else None
    return str(reason or "rejected")


def claim_refusal(claim: Any) -> str | None:
    """Why this claim may never be published, or ``None`` when it is eligible.

    The reasons are the claim's own state, in the order the evidence ledger
    records it: superseded, modelled, rejected/unverified, wrong document role.
    """
    if _get(claim, "superseded_by") is not None:
        return "claim_superseded"
    if str(_get(claim, "method") or "") == "modelled":
        return "claim_modelled"
    status = str(_get(claim, "verification_status") or "unverified")
    if status == "rejected":
        return f"claim_rejected.{_rejection_reason(claim)}"
    if status != "supported":
        return f"claim_{status}"
    role = _get(claim, "document_role")
    if role not in (None, "evidence"):
        return f"document_role.{role}"
    return None


# ------------------------------------------------------------------ tuple parts


def _amount(claim: Any) -> Decimal | None:
    value = _get(claim, "value")
    if isinstance(value, bool) or not isinstance(value, int | float | str | Decimal):
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not amount.is_finite() or amount < 0:
        return None
    return amount


def _currency(claim: Any) -> str | None:
    """The claim's printed currency code. Never inferred from the country."""
    unit = str(_get(claim, "unit") or "").strip().upper()
    return unit if _CURRENCY.match(unit) else None


def _period(claim: Any) -> tuple[str | None, str | None]:
    """``(cost period, refusal reason)`` from the claim's printed period."""
    qualifier = _get(claim, "qualifier") or {}
    printed = qualifier.get("period") if isinstance(qualifier, Mapping) else None
    if printed is None:
        return None, "missing_period"
    mapped = COST_PERIODS.get(str(printed))
    if mapped is None:
        return None, f"period_not_representable.{printed}"
    return mapped, None


def _basis(claim: Any, *, academic_year: Any = None) -> str | None:
    """The tuple's provenance beyond the number itself, when anything is printed.

    The academic year has no column of its own: it is a qualifier of the fee,
    so it is carried verbatim in ``basis`` rather than dropped.
    """
    qualifier = _get(claim, "qualifier") or {}
    if not isinstance(qualifier, Mapping):
        qualifier = {}
    parts = [f"predicate={_get(claim, 'predicate')}"]
    year = qualifier.get("academic_year") or academic_year
    if year is not None:
        parts.append(f"academic_year={year}")
    period_source = qualifier.get("period_source")
    if period_source is not None:
        parts.append(f"period_source={period_source}")
    currency_source = qualifier.get("currency_source")
    if currency_source is not None:
        parts.append(f"currency_source={currency_source}")
    return "; ".join(parts)


# ------------------------------------------------------------------ programme target


def _targets(
    rows: Sequence[Any],
    *,
    programmes_for: Callable[[int], Sequence[Any]],
) -> tuple[tuple[Any, ...], str | None]:
    """The programme rows one fee extraction may be attached to, or a reason.

    At most one target is returned: a fee extraction from an institution with
    several programmes cannot say which one it prices, and the scope gate
    already refuses multi-programme fee tables rather than letting one amount
    collapse onto every programme.
    """
    institution_ids = {
        int(_get(row, "entity_id"))
        for row in rows
        if _get(row, "entity_id") is not None and claim_refusal(row) is None
    }
    if not institution_ids:
        return (), "no_institution"
    if len(institution_ids) > 1:
        return (), "ambiguous_institution"
    candidates = list(programmes_for(next(iter(institution_ids))))
    if not candidates:
        return (), "no_programme"
    if len(candidates) > 1:
        return (), "ambiguous_programme"
    return tuple(candidates), None


# ------------------------------------------------------------------ plan + write


@dataclass(frozen=True)
class CostItemDraft:
    """One complete, sourced cost tuple for one programme."""

    programme_id: int
    category: str
    label: str
    amount: Decimal
    currency: str
    period: str
    basis: str | None
    confidence: float | None
    source_claim_id: int
    predicate: str

    def content(self) -> tuple[Any, ...]:
        """The row's content, without its id: the idempotency key."""
        return (
            self.programme_id,
            self.category,
            self.label,
            self.amount,
            self.currency,
            self.period,
            self.basis,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "programme_id": self.programme_id,
            "category": self.category,
            "label": self.label,
            "amount": str(self.amount),
            "currency": self.currency,
            "period": self.period,
            "basis": self.basis,
            "confidence": self.confidence,
            "source_claim_id": self.source_claim_id,
            "predicate": self.predicate,
        }

    def to_create(self) -> CostItemCreate:
        return CostItemCreate(
            programme_id=self.programme_id,
            category=self.category,  # type: ignore[arg-type]
            label=self.label,
            amount=self.amount,
            currency=self.currency,
            period=self.period,  # type: ignore[arg-type]
            basis=self.basis,
            source_claim_id=self.source_claim_id,
            confidence=self.confidence,
        )


@dataclass(frozen=True)
class CostItemPlan:
    """The pure plan: complete tuples, context claims and every refusal."""

    claims: int
    drafts: tuple[CostItemDraft, ...] = ()
    skipped: tuple[dict[str, Any], ...] = ()
    context_claims: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "claims": self.claims,
            "drafts": [draft.as_dict() for draft in self.drafts],
            "skipped": list(self.skipped),
            "context_claims": self.context_claims,
        }


def skip_counts(skipped: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Skip reasons, sorted: the ``cost_item_skipped.<reason>`` stage counts."""
    counts: dict[str, int] = {}
    for item in skipped:
        reason = str(item.get("reason") or "unknown")
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


def outcome_reason(outcome: Any, detail: Any) -> str:
    """One pre-claim extraction outcome -> a stable reason key.

    A rejected money field keeps the rejection's own head (``missing_period``,
    ``unparseable_unit``, ``ambiguous_money``) so the count names the stage
    reason, not just "rejected".
    """
    text = str(outcome or "unknown")
    if text == "rejected":
        head = str(detail or "").split(":", 1)[0].strip()
        return f"rejected.{head}" if head else "rejected"
    return text


def extraction_skip_counts(items: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Extraction refusal reasons with their recorded counts, sorted."""
    counts: dict[str, int] = {}
    for item in items:
        reason = outcome_reason(item.get("outcome"), item.get("detail"))
        counts[reason] = counts.get(reason, 0) + int(item.get("count") or 0)
    return dict(sorted(counts.items()))


def _skip(claim: Any, reason: str, **detail: Any) -> dict[str, Any]:
    return {
        "claim_id": _get(claim, "id"),
        "extraction_id": _get(claim, "extraction_id"),
        "predicate": _get(claim, "predicate"),
        "reason": reason,
        **detail,
    }


def plan_cost_items(
    claims: Sequence[Any],
    *,
    programmes_for: Callable[[int], Sequence[Any]],
) -> CostItemPlan:
    """Group fee claims by extraction and plan one cost tuple per amount.

    ``programmes_for(institution_id)`` is the programme lookup (the repo in
    production, a dict in tests). Nothing is written here.
    """
    by_extraction: dict[int, list[Any]] = defaultdict(list)
    skipped: list[dict[str, Any]] = []
    context_claims = 0
    for claim in claims:
        extraction_id = _get(claim, "extraction_id")
        if extraction_id is None:
            skipped.append(_skip(claim, "no_extraction"))
            continue
        by_extraction[int(extraction_id)].append(claim)

    drafts: list[CostItemDraft] = []
    for extraction_id in sorted(by_extraction):
        rows = by_extraction[extraction_id]
        refusal = {id(row): claim_refusal(row) for row in rows}
        live_amounts: list[Any] = []
        academic_years: list[str] = []
        for row in rows:
            predicate = str(_get(row, "predicate"))
            reason = refusal[id(row)]
            if reason is not None:
                skipped.append(_skip(row, reason))
            elif predicate in FEE_CONTEXT_PREDICATES:
                context_claims += 1
                if predicate == "fee.academic_year":
                    year = str(_get(row, "value") or "").strip()
                    if year and year not in academic_years:
                        academic_years.append(year)
            elif predicate in FEE_AGGREGATE_PREDICATES:
                skipped.append(_skip(row, "aggregate_total_refused"))
            elif predicate == EXAM_FEE_PREDICATE:
                skipped.append(_skip(row, "exam_fee_not_programme_cost"))
            elif predicate in FEE_AMOUNT_CATEGORIES:
                live_amounts.append(row)
            else:
                skipped.append(_skip(row, "unknown_predicate"))

        if not live_amounts:
            continue
        # A document-level academic year is printed evidence for its amounts;
        # it is carried into `basis` when the amount's own qualifier has none.
        printed_year = ",".join(academic_years) or None
        targets, target_reason = _targets(rows, programmes_for=programmes_for)
        for row in live_amounts:
            if target_reason is not None:
                skipped.append(_skip(row, target_reason))
                continue
            amount = _amount(row)
            if amount is None:
                skipped.append(_skip(row, "invalid_amount"))
                continue
            currency = _currency(row)
            if currency is None:
                skipped.append(_skip(row, "missing_currency"))
                continue
            period, period_reason = _period(row)
            if period_reason is not None:
                skipped.append(_skip(row, period_reason))
                continue
            assert period is not None
            predicate = str(_get(row, "predicate"))
            for programme in targets:
                drafts.append(
                    CostItemDraft(
                        programme_id=int(_get(programme, "id")),
                        category=FEE_AMOUNT_CATEGORIES[predicate],
                        label=_LABELS[predicate],
                        amount=amount,
                        currency=currency,
                        period=period,
                        basis=_basis(row, academic_year=printed_year),
                        confidence=(
                            float(_get(row, "confidence"))
                            if _get(row, "confidence") is not None
                            else None
                        ),
                        source_claim_id=int(_get(row, "id")),
                        predicate=predicate,
                    )
                )
    return CostItemPlan(
        claims=len(claims),
        drafts=tuple(drafts),
        skipped=tuple(skipped),
        context_claims=context_claims,
    )


@dataclass(frozen=True)
class CostItemPlanEntry:
    """One draft and what the write path did with it."""

    draft: CostItemDraft
    action: str  # create | update | unchanged
    written: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {**self.draft.as_dict(), "action": self.action, "written": self.written}


@dataclass(frozen=True)
class CostItemResult:
    """The full plan (and, without a dry run, the written outcome)."""

    claims: int
    entries: tuple[CostItemPlanEntry, ...]
    written: int
    removed: int
    skipped: tuple[dict[str, Any], ...] = field(default=())
    context_claims: int = 0
    extraction_skipped: tuple[dict[str, Any], ...] = field(default=())
    dry_run: bool = False

    @property
    def created(self) -> int:
        return sum(1 for entry in self.entries if entry.action == "create")

    @property
    def updated(self) -> int:
        return sum(1 for entry in self.entries if entry.action == "update")

    @property
    def unchanged(self) -> int:
        return sum(1 for entry in self.entries if entry.action == "unchanged")

    def as_dict(self) -> dict[str, Any]:
        return {
            "claims": self.claims,
            "entries": [entry.as_dict() for entry in self.entries],
            "written": self.written,
            "removed": self.removed,
            "created": self.created,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "skipped": list(self.skipped),
            "context_claims": self.context_claims,
            "extraction_skipped": list(self.extraction_skipped),
            "dry_run": self.dry_run,
        }


def _row_content(row: Any) -> tuple[Any, ...]:
    return (
        int(_get(row, "programme_id")),
        str(_get(row, "category")),
        str(_get(row, "label")),
        Decimal(str(_get(row, "amount"))),
        str(_get(row, "currency")),
        str(_get(row, "period")),
        _get(row, "basis"),
    )


def materialise_cost_items(
    costs: Any,
    claims: Sequence[Any],
    *,
    programmes_for: Callable[[int], Sequence[Any]],
    extraction_skipped: Sequence[Mapping[str, Any]] = (),
    dry_run: bool = False,
) -> CostItemResult:
    """Plan against existing rows and write the changed tuples.

    ``costs`` needs ``list_for_source`` / ``replace_for_source`` /
    ``delete_for_source`` (the :class:`~fmd.db.repositories.CostItemsRepo`
    interface; test fakes use the same three methods).
    """
    plan = plan_cost_items(claims, programmes_for=programmes_for)
    by_source: dict[int, list[CostItemDraft]] = defaultdict(list)
    for draft in plan.drafts:
        by_source[draft.source_claim_id].append(draft)

    entries: list[CostItemPlanEntry] = []
    written = 0
    for source_claim_id in sorted(by_source):
        desired = sorted(by_source[source_claim_id], key=lambda draft: repr(draft.content()))
        existing = costs.list_for_source(source_claim_id)
        current = sorted((_row_content(row) for row in existing), key=repr)
        wanted = sorted((draft.content() for draft in desired), key=repr)
        if existing and current == wanted:
            action = "unchanged"
        elif existing:
            action = "update"
        else:
            action = "create"
        wrote = False
        if action != "unchanged" and not dry_run:
            costs.replace_for_source(source_claim_id, [draft.to_create() for draft in desired])
            wrote = True
            written += 1
        for draft in desired:
            entries.append(CostItemPlanEntry(draft=draft, action=action, written=wrote))

    # A claim that no longer yields a tuple must not leave its old row behind
    # (a superseded or rejected fee is not evidence any more).
    skipped_ids = {
        int(item["claim_id"])
        for item in plan.skipped
        if item.get("claim_id") is not None
        and (
            str(item.get("predicate")) in FEE_AMOUNT_CATEGORIES
            or str(item.get("predicate")) in FEE_AGGREGATE_PREDICATES
        )
        and int(item["claim_id"]) not in by_source
    }
    removed = 0
    for claim_id in sorted(skipped_ids):
        existing = costs.list_for_source(claim_id)
        if not existing:
            continue
        if not dry_run:
            costs.delete_for_source(claim_id)
        removed += len(existing)

    return CostItemResult(
        claims=plan.claims,
        entries=tuple(entries),
        written=written,
        removed=removed,
        skipped=plan.skipped,
        context_claims=plan.context_claims,
        extraction_skipped=tuple(dict(item) for item in extraction_skipped),
        dry_run=dry_run,
    )


def materialise_cost_items_from_database(
    database: Any,
    *,
    dry_run: bool = False,
) -> CostItemResult:
    """One-shot materialisation against the database's stored fee claims."""
    from fmd.db.repositories import CostItemsRepo, ProgrammesRepo

    costs = CostItemsRepo(database)
    programmes = ProgrammesRepo(database)
    claims = costs.claims_for_materialisation(COST_PREDICATES)
    extraction_skipped = costs.extraction_outcome_counts(COST_PREDICATES, EXTRACTION_FAMILIES)
    return materialise_cost_items(
        costs,
        claims,
        programmes_for=programmes.list_for_institution,
        extraction_skipped=extraction_skipped,
        dry_run=dry_run,
    )


__all__ = [
    "COST_PERIODS",
    "COST_PREDICATES",
    "EXAM_FEE_PREDICATE",
    "EXTRACTION_FAMILIES",
    "FEE_AGGREGATE_PREDICATES",
    "FEE_AMOUNT_CATEGORIES",
    "FEE_CONTEXT_PREDICATES",
    "CostItemDraft",
    "CostItemPlan",
    "CostItemPlanEntry",
    "CostItemResult",
    "claim_refusal",
    "extraction_skip_counts",
    "materialise_cost_items",
    "materialise_cost_items_from_database",
    "outcome_reason",
    "plan_cost_items",
    "skip_counts",
]
