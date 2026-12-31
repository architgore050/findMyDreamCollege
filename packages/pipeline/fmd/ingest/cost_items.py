"""Materialise ``cost_items`` rows from supported fee claims.

A fee is a tuple, not a number: amount + printed currency + printed period
(+ the academic year when the document prints one). A claim missing any
required component is reported with a reason and writes no row - UNKNOWN is a
value, never an assumed currency or an annualised semester.

Fragments printed in the same document are joined before refusing: an amount
whose own span omits the period (or currency) borrows the document-level
``fee.period`` (or ``fee.currency``) claim when the document prints exactly one
of them, and records the join in ``basis``. Two different printed values cannot
say which one prices the amount, so they stay refused. Nothing is assumed:
every joined part is a resolved, sourced claim.

Programme attribution is explicit, and it is evaluated only after the tuple
itself is complete: amount, currency and period defects (including
``period_not_representable`` for a printed semester) are reported first, never
masked behind an attribution reason. A fee attaches when the institution has
exactly one programme, or — with several candidates — when the claim's own
quote/row-label exactly names one programme row (ER-normalised, plural-folded
token sequence, verbatim in the quote or equal to the named field; fuzzy or
partial matches never attach). Anything else from a multi-programme
institution is refused with a reason instead of guessed onto every programme.
When the institution has no programme at all, an institution-level row is
written only when the document itself says the fee is institution-wide.

A printed first-year total is a summary, not a component: it materialises only
when no component prices the same scope, under an explicit aggregate basis, so
it can never be added to its own components.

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
from typing import Any, get_args

from fmd.db.repositories import CostItemCreate
from fmd.er.normalise import normalise_name
from fmd.extract.validate import RejectionReason, printed_currency, printed_period
from fmd.ingest.programmes import _fold_plural
from fmd.orchestrate.ledger import counter_code
from fmd.programmes.normalise import joined_form, joined_window_contains, raw_token_sequence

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

#: Wording that states a fee applies to the whole institution, not one
#: programme. It is the deterministic backstop for the attribution gate: an
#: institution-level cost item is only allowed when the document says so.
INSTITUTION_SCOPE = re.compile(
    r"(?i)\b(?:institution[-\s]wide|college[-\s]wide"
    r"|all\s+(?:the\s+)?(?:programmes?|courses?|departments?|students?)"
    r"|common\s+(?:fee|to\s+all)|applicable\s+to\s+all"
    r"|for\s+all\s+(?:programmes?|courses?|students?))\b"
)

#: The aggregate amount predicate and the basis name it materialises under.
AGGREGATE_BASIS = "total_first_year"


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
        # The verifier's reason is prose; it belongs in the skip record's
        # ``detail`` (see plan_cost_items), never in the counter code.
        return "claim_rejected"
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
        # The printed value is evidence detail, not part of the code: the
        # caller records it in the skip detail (a printed semester fee is
        # refused here, never annualised).
        return None, "period_not_representable"
    return mapped, None


def _basis(
    claim: Any,
    *,
    academic_year: Any = None,
    period_source: str | None = None,
    currency_source: str | None = None,
    aggregate: str | None = None,
) -> str | None:
    """The tuple's provenance beyond the number itself, when anything is printed.

    The academic year has no column of its own: it is a qualifier of the fee,
    so it is carried verbatim in ``basis`` rather than dropped. A period or
    currency joined from a document-level context claim records that source the
    same way an extraction-time sibling does (``period_source=fee.period``);
    ``@document`` marks the join as the document-scoped one, not a same-window
    sibling. An aggregate names its basis (``aggregate=fee.total_first_year``)
    so a total is never mistaken for a component.
    """
    qualifier = _get(claim, "qualifier") or {}
    if not isinstance(qualifier, Mapping):
        qualifier = {}
    parts = [f"predicate={_get(claim, 'predicate')}"]
    year = qualifier.get("academic_year") or academic_year
    if year is not None:
        parts.append(f"academic_year={year}")
    source = qualifier.get("period_source") or period_source
    if source is not None:
        parts.append(f"period_source={source}")
    source = qualifier.get("currency_source") or currency_source
    if source is not None:
        parts.append(f"currency_source={source}")
    if aggregate is not None:
        parts.append(f"aggregate={aggregate}")
    return "; ".join(parts)


# ------------------------------------------------------------------ programme target


@dataclass(frozen=True)
class _Target:
    """Where one fee tuple attaches: a programme, or the institution itself."""

    programme_id: int | None
    entity_id: int | None


def _institution_scoped(rows: Sequence[Any]) -> bool:
    """Whether the printed fee evidence says it applies to the whole institution.

    Reads only verbatim claim text (quote, row/column labels, section heading),
    never the document title: a fee table that says "all programmes" is
    institution-scoped, one that names one course is not.
    """
    for row in rows:
        if claim_refusal(row) is not None:
            continue
        qualifier = _get(row, "qualifier") or {}
        if not isinstance(qualifier, Mapping):
            qualifier = {}
        row_context = qualifier.get("row") or {}
        if not isinstance(row_context, Mapping):
            row_context = {}
        text = " ".join(
            part
            for part in (
                str(_get(row, "quote") or ""),
                str(qualifier.get("context_quote") or ""),
                str(qualifier.get("section_heading") or ""),
                str(row_context.get("row_label") or ""),
                str(row_context.get("column_header") or ""),
            )
            if part
        )
        if INSTITUTION_SCOPE.search(text):
            return True
    return False


def _folded_token_sequence(text: Any) -> tuple[str, ...]:
    """ER-normalised, plural-folded token sequence of one printed name/text."""
    return tuple(_fold_plural(token) for token in normalise_name(str(text or "")).text.split())


def _is_contiguous_subsequence(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    return any(
        tuple(haystack[start : start + len(needle)]) == tuple(needle)
        for start in range(len(haystack) - len(needle) + 1)
    )


def _candidate_sequences(candidate: Any) -> set[tuple[str, ...]]:
    """The exact token sequences a programme row answers to (key and name)."""
    sequences: set[tuple[str, ...]] = set()
    for attr in ("normalised_name", "name"):
        sequence = _folded_token_sequence(_get(candidate, attr))
        if sequence:
            sequences.add(sequence)
    return sequences


def _raw_folded_sequence(text: Any) -> tuple[str, ...]:
    """Raw (stopword-keeping), plural-folded token sequence of one print.

    Unlike the ER-normalised sequence this preserves the printed tokenisation
    (and stopwords), so a glued print (``Bachelorof``) joins to the same form
    as its spaced print (``Bachelor of``) under :func:`joined_form`.
    """
    return tuple(_fold_plural(token) for token in raw_token_sequence(str(text or "")))


def _candidate_raw_sequences(candidate: Any) -> set[tuple[str, ...]]:
    """Raw folded token sequences a programme row answers to (key and name)."""
    sequences: set[tuple[str, ...]] = set()
    for attr in ("normalised_name", "name"):
        sequence = _raw_folded_sequence(_get(candidate, attr))
        if sequence:
            sequences.add(sequence)
    return sequences


def _named_programme_match(row: Any, candidates: Sequence[Any]) -> Any | None:
    """The one candidate a fee claim exactly names, or ``None``.

    Exact means exact after ER normalisation and the plural fold: a named
    field (qualifier programme name or row label) must equal a candidate's
    name/key sequence, and free text (the claim's quote, context quote,
    section heading, column header) must contain that sequence verbatim as a
    contiguous token run. A partial or fuzzy overlap (``Medical Laboratory``
    for ``Bachelor of Medical Laboratory Science``) is not a match. Only the
    amount claim's own text is read — never another row's quote.

    The same exactness is also judged on raw joined forms: a glued print in
    the source name (``Bachelorof Medical Laboratory Science``) and the
    spaced print in the fee quote (``Bachelor of Medical Laboratory
    Science``) differ only in tokenisation, so a named field must join-equal
    the candidate and free text must contain a window that joins-equal it.
    Joined equality is still exact — a fuzzy or partial overlap never joins
    equal — and the unique-candidate rule below is unchanged: zero or two
    joined matches refuse exactly like zero or two sequence matches.
    """
    qualifier = _get(row, "qualifier") or {}
    if not isinstance(qualifier, Mapping):
        qualifier = {}
    row_context = qualifier.get("row") or {}
    if not isinstance(row_context, Mapping):
        row_context = {}
    exact_texts = [
        str(qualifier.get("programme_name") or qualifier.get("programme") or ""),
        str(row_context.get("row_label") or ""),
    ]
    free_texts = [
        str(_get(row, "quote") or ""),
        str(qualifier.get("context_quote") or ""),
        str(qualifier.get("section_heading") or ""),
        str(row_context.get("column_header") or ""),
    ]
    exact_sequences = [_folded_token_sequence(text) for text in exact_texts if str(text).strip()]
    free_sequences = [_folded_token_sequence(text) for text in free_texts if str(text).strip()]
    exact_raw = [_raw_folded_sequence(text) for text in exact_texts if str(text).strip()]
    free_raw = [_raw_folded_sequence(text) for text in free_texts if str(text).strip()]
    matched: list[Any] = []
    for candidate in candidates:
        sequences = _candidate_sequences(candidate)
        raw_sequences = _candidate_raw_sequences(candidate)
        if (
            any(sequence in sequences for sequence in exact_sequences)
            or any(
                _is_contiguous_subsequence(sequence, free)
                for free in free_sequences
                for sequence in sequences
            )
            or any(
                joined_form(sequence) == joined_form(exact)
                for exact in exact_raw
                for sequence in raw_sequences
            )
            or any(
                joined_window_contains(free, sequence)
                for free in free_raw
                for sequence in raw_sequences
            )
        ):
            matched.append(candidate)
    if len(matched) != 1:
        return None
    return matched[0]


def _target_for_claim(
    row: Any,
    rows: Sequence[Any],
    *,
    programmes_for: Callable[[int], Sequence[Any]],
) -> tuple[_Target | None, str | None, str | None]:
    """Where one complete fee tuple attaches: ``(target, reason, named)``.

    Attribution is per amount claim, evaluated only after the tuple itself is
    complete (the planner checks amount/currency/period first, so a tuple
    defect is never masked behind an attribution reason). Exactly one
    candidate programme attaches directly; with several candidates, an exact
    named-programme match in the claim's own quote/row-label attaches to that
    one row (``named`` carries its normalised name for the basis), and
    anything else stays ``ambiguous_programme``. When the institution has no
    programme at all, an institution-level row is allowed only if the
    document itself states the fee is institution-wide.
    """
    institution_ids = {
        int(_get(item, "entity_id"))
        for item in rows
        if _get(item, "entity_id") is not None and claim_refusal(item) is None
    }
    if not institution_ids:
        return None, "no_institution", None
    if len(institution_ids) > 1:
        return None, "ambiguous_institution", None
    institution_id = next(iter(institution_ids))
    candidates = list(programmes_for(institution_id))
    if not candidates:
        if _institution_scoped(rows):
            return _Target(programme_id=None, entity_id=institution_id), None, None
        return None, "no_programme", None
    if len(candidates) == 1:
        return (
            _Target(programme_id=int(_get(candidates[0], "id")), entity_id=None),
            None,
            None,
        )
    matched = _named_programme_match(row, candidates)
    if matched is None:
        return None, "ambiguous_programme", None
    return (
        _Target(programme_id=int(_get(matched, "id")), entity_id=None),
        None,
        str(_get(matched, "normalised_name") or _get(matched, "name") or ""),
    )


# ------------------------------------------------------------------ plan + write


def _claim_method(claim: Any) -> str | None:
    """The source claim's own provenance method, verbatim (or None).

    This is the mapping migration 0037's backfill used
    (``cost_items.method = claims.method`` of the source claim) and the
    API's scoring fallback mirrors (row method, else source claim's).
    It is never hardcoded: a derived amount claim yields a derived cost
    row, an extracted one an extracted row, a claim with no method a
    NULL row the API honestly reports as unknown.
    """
    raw = _get(claim, "method")
    text = str(raw).strip() if raw is not None else ""
    return text or None


@dataclass(frozen=True)
class CostItemDraft:
    """One complete, sourced cost tuple for one programme (or institution)."""

    programme_id: int | None
    category: str
    label: str
    amount: Decimal
    currency: str
    period: str
    basis: str | None
    confidence: float | None
    source_claim_id: int
    predicate: str
    entity_id: int | None = None
    method: str | None = None

    def content(self) -> tuple[Any, ...]:
        """The row's content, without its id: the idempotency key."""
        return (
            self.programme_id,
            self.entity_id,
            self.category,
            self.label,
            self.amount,
            self.currency,
            self.period,
            self.basis,
            self.method,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "programme_id": self.programme_id,
            "entity_id": self.entity_id,
            "category": self.category,
            "label": self.label,
            "amount": str(self.amount),
            "currency": self.currency,
            "period": self.period,
            "basis": self.basis,
            "confidence": self.confidence,
            "method": self.method,
            "source_claim_id": self.source_claim_id,
            "predicate": self.predicate,
        }

    def to_create(self) -> CostItemCreate:
        return CostItemCreate(
            programme_id=self.programme_id,
            entity_id=self.entity_id,
            category=self.category,  # type: ignore[arg-type]
            label=self.label,
            amount=self.amount,
            currency=self.currency,
            period=self.period,  # type: ignore[arg-type]
            basis=self.basis,
            source_claim_id=self.source_claim_id,
            confidence=self.confidence,
            method=self.method,
        )


@dataclass(frozen=True)
class CostItemPlan:
    """The pure plan: complete tuples, context claims and every refusal.

    ``claims`` always equals ``context_claims + len(skipped) + claimed``: every
    examined fee claim lands in exactly one bucket, so no claim is lost and none
    is counted twice.
    """

    claims: int
    drafts: tuple[CostItemDraft, ...] = ()
    skipped: tuple[dict[str, Any], ...] = ()
    context_claims: int = 0
    claimed: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "claims": self.claims,
            "drafts": [draft.as_dict() for draft in self.drafts],
            "skipped": list(self.skipped),
            "context_claims": self.context_claims,
            "claimed": self.claimed,
        }


def skip_counts(skipped: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Skip reasons, sorted: the ``cost_item_skipped.<reason>`` stage counts.

    Reasons pass through :func:`counter_code` so a legacy record whose reason
    still embeds prose lands in its code bucket; the prose itself stays in
    the skip record.
    """
    counts: dict[str, int] = {}
    for item in skipped:
        reason = counter_code(str(item.get("reason") or "unknown"))
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


#: The extraction rejection-code vocabulary a ``rejected`` outcome's detail
#: head must belong to before it may name a counter bucket.
REJECTION_REASONS: frozenset[str] = frozenset(get_args(RejectionReason))


def outcome_reason(outcome: Any, detail: Any) -> str:
    """One pre-claim extraction outcome -> a stable reason key.

    A rejected money field keeps the rejection's own head (``missing_period``,
    ``unparseable_unit``, ``ambiguous_money``) so the count names the stage
    reason, not just "rejected". The head is only trusted when it is one of
    the extraction rejection codes; any other detail prose collapses to the
    bare ``rejected`` code (the prose stays in the outcome record).
    """
    text = str(outcome or "unknown")
    if text == "rejected":
        head = str(detail or "").split(":", 1)[0].strip()
        return f"rejected.{head}" if head in REJECTION_REASONS else "rejected"
    return counter_code(text)


def extraction_skip_counts(items: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Extraction refusal reasons with their recorded counts, sorted."""
    counts: dict[str, int] = {}
    for item in items:
        reason = counter_code(outcome_reason(item.get("outcome"), item.get("detail")))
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


@dataclass
class _DocumentContext:
    """Printed document-level fee context, joined only when unambiguous.

    ``fee.period`` / ``fee.currency`` are document-scoped by schema: a table
    prints the period once in a header and leaves every cell without it. The
    same extraction's context claims are therefore the sourced fallback for an
    amount whose own span omits them - but only when the document prints ONE
    value: two different periods cannot say which one prices the amount.
    """

    periods: list[tuple[str, str]] = field(default_factory=list)
    currencies: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)


def _add_unique(values: list[Any], value: Any) -> None:
    if value not in values:
        values.append(value)


def _resolve_period(
    claim: Any, context: _DocumentContext
) -> tuple[str | None, str | None, str | None, str | None]:
    """``(cost period, refusal reason, joined source, refusal detail)``."""
    period, reason = _period(claim)
    if reason != "missing_period":
        detail = None
        if reason == "period_not_representable":
            qualifier = _get(claim, "qualifier") or {}
            printed = qualifier.get("period") if isinstance(qualifier, Mapping) else None
            detail = f"printed period {printed!r} has no cost_items period"
        return period, reason, None, detail
    mapped = sorted({mapped for _raw, mapped in context.periods})
    if len(mapped) > 1:
        return None, "ambiguous_period_context", None, None
    if not mapped:
        return None, "missing_period", None, None
    cost_period = COST_PERIODS.get(mapped[0])
    if cost_period is None:
        detail = f"printed period {mapped[0]!r} has no cost_items period"
        return None, "period_not_representable", None, detail
    return cost_period, None, "fee.period@document", None


def _resolve_currency(
    claim: Any, context: _DocumentContext
) -> tuple[str | None, str | None, str | None]:
    """``(currency, refusal reason, joined source)`` for one amount claim."""
    own = _currency(claim)
    if own is not None:
        return own, None, None
    codes = sorted(set(context.currencies))
    if len(codes) > 1:
        return None, "ambiguous_currency_context", None
    if not codes:
        return None, "missing_currency", None
    return codes[0], None, "fee.currency@document"


@dataclass(frozen=True)
class _Candidate:
    """One amount resolved to a full tuple, before aggregate reconciliation."""

    row: Any
    target: _Target
    category: str
    label: str
    amount: Decimal
    currency: str
    period: str
    basis: str | None
    year: str | None
    aggregate: bool


_ScopeKey = tuple[str, int]
_ComponentKey = tuple[_ScopeKey, str | None]


def _scope_key(candidate: _Candidate) -> _ScopeKey:
    if candidate.target.programme_id is not None:
        return "programme", candidate.target.programme_id
    assert candidate.target.entity_id is not None
    return "institution", candidate.target.entity_id


def _component_present(
    scope: _ScopeKey, year: str | None, component_keys: set[_ComponentKey]
) -> bool:
    """Whether a component already prices this scope (any year when unknown)."""
    for component_scope, component_year in component_keys:
        if component_scope != scope:
            continue
        if year is None or component_year is None or year == component_year:
            return True
    return False


def _draft_of(candidate: _Candidate) -> CostItemDraft:
    row = candidate.row
    return CostItemDraft(
        programme_id=candidate.target.programme_id,
        entity_id=candidate.target.entity_id,
        category=candidate.category,
        label=candidate.label,
        amount=candidate.amount,
        currency=candidate.currency,
        period=candidate.period,
        basis=candidate.basis,
        confidence=(
            float(_get(row, "confidence")) if _get(row, "confidence") is not None else None
        ),
        source_claim_id=int(_get(row, "id")),
        predicate=str(_get(row, "predicate")),
        method=_claim_method(row),
    )


def _reconcile_aggregates(
    candidates: Sequence[_Candidate], skipped: list[dict[str, Any]]
) -> list[CostItemDraft]:
    """Keep a printed total only when it is the sole price of its scope.

    A first-year total summarises components. Materialising it beside them
    would add the same rupees twice, so it is refused with a reason when any
    component prices the same programme (or institution) and academic year.
    When it is the only evidence, it is materialised under an explicit
    ``aggregate=total_first_year`` basis - never as a tuition row - so the
    consumer can tell a total from a component. Two conflicting printed totals
    for one scope are UNKNOWN, not a coin flip: both are refused.
    """
    component_keys = {
        (_scope_key(candidate), candidate.year)
        for candidate in candidates
        if not candidate.aggregate
    }
    groups: dict[tuple[tuple[str, int], str | None], list[_Candidate]] = defaultdict(list)
    for candidate in candidates:
        if candidate.aggregate:
            groups[(_scope_key(candidate), candidate.year)].append(candidate)
    keep: set[int] = set()
    for (scope, year), group in groups.items():
        ordered = sorted(group, key=lambda item: int(_get(item.row, "id") or 0))
        if _component_present(scope, year, component_keys):
            for candidate in ordered:
                skipped.append(
                    _skip(
                        candidate.row,
                        "aggregate_total_refused",
                        detail="a component already prices this scope; a total would double count",
                    )
                )
        elif len({(item.amount, item.currency, item.period) for item in ordered}) > 1:
            for candidate in ordered:
                skipped.append(
                    _skip(
                        candidate.row,
                        "aggregate_ambiguous",
                        detail="the document prints conflicting first-year totals",
                    )
                )
        else:
            keep.add(id(ordered[0]))
            for candidate in ordered[1:]:
                skipped.append(
                    _skip(
                        candidate.row,
                        "aggregate_duplicate",
                        detail=f"the same printed total as claim {_get(ordered[0].row, 'id')}",
                    )
                )
    return [
        _draft_of(candidate)
        for candidate in candidates
        if not candidate.aggregate or id(candidate) in keep
    ]


def plan_cost_items(
    claims: Sequence[Any],
    *,
    programmes_for: Callable[[int], Sequence[Any]],
) -> CostItemPlan:
    """Group fee claims by extraction and plan one cost tuple per amount.

    ``programmes_for(institution_id)`` is the programme lookup (the repo in
    production, a dict in tests). Nothing is written here.

    Fee fragments are joined per extraction (one document) before refusing: an
    amount that prints no period of its own borrows the document-level
    ``fee.period`` claim when the document prints exactly one, and records the
    join in ``basis``. A document that prints two different periods cannot say
    which one prices the amount, so it refuses instead of guessing. Currency is
    joined the same way. Nothing is ever defaulted: a joined value is a
    resolved, sourced claim.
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

    candidates: list[_Candidate] = []
    for extraction_id in sorted(by_extraction):
        rows = by_extraction[extraction_id]
        context = _DocumentContext()
        live_amounts: list[Any] = []
        for row in rows:
            predicate = str(_get(row, "predicate"))
            reason = claim_refusal(row)
            if reason is not None:
                if reason == "claim_rejected":
                    # Code in the reason, the verifier's prose in the detail.
                    skipped.append(_skip(row, reason, detail=_rejection_reason(row)))
                else:
                    skipped.append(_skip(row, reason))
            elif predicate in FEE_CONTEXT_PREDICATES:
                context_claims += 1
                value = str(_get(row, "value") or "").strip()
                if predicate == "fee.academic_year":
                    if value:
                        _add_unique(context.years, value)
                elif predicate == "fee.period":
                    mapped = printed_period(value)
                    if mapped is not None:
                        context.periods.append((value, mapped))
                elif predicate == "fee.currency":
                    code = printed_currency(value)
                    if code is not None:
                        _add_unique(context.currencies, code)
            elif predicate == EXAM_FEE_PREDICATE:
                skipped.append(_skip(row, "exam_fee_not_programme_cost"))
            elif predicate in FEE_AMOUNT_CATEGORIES or predicate in FEE_AGGREGATE_PREDICATES:
                live_amounts.append(row)
            else:
                skipped.append(_skip(row, "unknown_predicate"))

        if not live_amounts:
            continue
        # A document-level academic year is printed evidence for its amounts;
        # it is carried into `basis` when the amount's own qualifier has none.
        printed_year = ",".join(context.years) or None
        for row in live_amounts:
            # Tuple completeness BEFORE attribution: amount, then currency,
            # then period (incl. period_not_representable) are evaluated
            # first, so an incomplete tuple reports its own defect and is
            # never masked behind no_programme/ambiguous_programme. The
            # outcome (no claim written) is identical either way.
            amount = _amount(row)
            if amount is None:
                skipped.append(_skip(row, "invalid_amount"))
                continue
            currency, currency_reason, currency_source = _resolve_currency(row, context)
            if currency_reason is not None:
                skipped.append(_skip(row, currency_reason))
                continue
            assert currency is not None
            period, period_reason, period_source, period_detail = _resolve_period(row, context)
            if period_reason is not None:
                if period_detail is not None:
                    skipped.append(_skip(row, period_reason, detail=period_detail))
                else:
                    skipped.append(_skip(row, period_reason))
                continue
            assert period is not None
            target, target_reason, named_programme = _target_for_claim(
                row, rows, programmes_for=programmes_for
            )
            if target_reason is not None:
                skipped.append(_skip(row, target_reason))
                continue
            assert target is not None
            predicate = str(_get(row, "predicate"))
            aggregate = predicate in FEE_AGGREGATE_PREDICATES
            qualifier = _get(row, "qualifier") or {}
            if not isinstance(qualifier, Mapping):
                qualifier = {}
            year = qualifier.get("academic_year") or (
                context.years[0] if len(context.years) == 1 else None
            )
            category = "misc" if aggregate else FEE_AMOUNT_CATEGORIES[predicate]
            label = "First-year total fee" if aggregate else _LABELS[predicate]
            basis = _basis(
                row,
                academic_year=printed_year,
                period_source=period_source,
                currency_source=currency_source,
                aggregate=AGGREGATE_BASIS if aggregate else None,
            )
            if named_programme:
                basis = f"{basis}; programme_named={named_programme}"
            candidates.append(
                _Candidate(
                    row=row,
                    target=target,
                    category=category,
                    label=label,
                    amount=amount,
                    currency=currency,
                    period=period,
                    basis=basis,
                    year=str(year) if year is not None else None,
                    aggregate=aggregate,
                )
            )

    drafts = _reconcile_aggregates(candidates, skipped)
    claimed = len({draft.source_claim_id for draft in drafts})
    assert len(claims) == context_claims + len(skipped) + claimed, (
        "every fee claim lands in exactly one bucket"
    )
    return CostItemPlan(
        claims=len(claims),
        drafts=tuple(drafts),
        skipped=tuple(skipped),
        context_claims=context_claims,
        claimed=claimed,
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
    claimed: int = 0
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
            "claimed": self.claimed,
            "extraction_skipped": list(self.extraction_skipped),
            "dry_run": self.dry_run,
        }


def _row_content(row: Any) -> tuple[Any, ...]:
    programme_id = _get(row, "programme_id")
    entity_id = _get(row, "entity_id")
    return (
        int(programme_id) if programme_id is not None else None,
        int(entity_id) if entity_id is not None else None,
        str(_get(row, "category")),
        str(_get(row, "label")),
        Decimal(str(_get(row, "amount"))),
        str(_get(row, "currency")),
        str(_get(row, "period")),
        _get(row, "basis"),
        _claim_method(row),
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
        claimed=plan.claimed,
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
    "AGGREGATE_BASIS",
    "COST_PERIODS",
    "COST_PREDICATES",
    "EXAM_FEE_PREDICATE",
    "EXTRACTION_FAMILIES",
    "FEE_AGGREGATE_PREDICATES",
    "FEE_AMOUNT_CATEGORIES",
    "FEE_CONTEXT_PREDICATES",
    "INSTITUTION_SCOPE",
    "REJECTION_REASONS",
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
