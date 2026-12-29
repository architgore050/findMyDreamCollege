"""Deterministic date-value checks for the verifier (verify-phase1 Fix 1).

The measured failure (claim 1389): a ``registration_closes`` claim whose value
was the FIRST date of a printed range ("opens 10.10.2026 … closes
18.10.2026") verified ``supported`` — the model judged quote-vs-predicate
without ever seeing the claimed value, so a value-blind range-start
endpoint passed. Extraction already derives date values deterministically
and predicate-aware (opens = first date, closes = last date, sitting_dates
= every date as an ISO list, every other date predicate = exactly one
date); the verifier never recomputed that derivation.

This module is the recomputation, mirroring :mod:`fmd.verify.duration`:
before any model call, a date claim's expected value is re-derived from its
quote through the SAME derivation extraction uses
(:func:`fmd.extract.validate._date_derived_value` — one parser, never a
second copy) and compared with the claim value, which stays out of the
model payload:

* a mismatch (including a derived refusal: no parseable date, or several
  dates for a single-date predicate) -> deterministic REJECT
  (``verified_by="date_value_policy"``, coded reason carrying the expected
  value);
* agreement -> NO opinion: the claim falls through to the model unchanged.
  Reject-only is deliberate for this batch: deterministic support on
  agreement would save calls, but the quote is often a sub-span of the
  printed window, and only the model judges which printed date owns the
  predicate — the policy's job here is to catch values the printed span
  itself contradicts, never to bless them on arithmetic alone;
* ``exam.sitting_dates`` additionally requires the ISO-list shape: a legacy
  prose-string value rejects coded (``shape_not_date_list``) so the claim
  is honestly UNKNOWN downstream until a re-extraction at the current
  derivation emits the list shape.

Claims are append-only (invariant 8): the expected value travels on the
decision notes, never onto the claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from fmd.score.predicates import PredicateRuleView
from fmd.verify.types import ClaimView

__all__ = ["DateVerdict", "date_value_verdict"]

_SITTING_PREDICATES = frozenset({"exam.sitting_dates"})


@dataclass(frozen=True)
class DateVerdict:
    """The deterministic decision for one claim, before any model verdict."""

    status: Literal["supported", "rejected"]
    verdict: str
    reason: str
    derived_from: str | None = None


def date_value_verdict(
    view: ClaimView, rule: PredicateRuleView | None, *, text: str | None = None
) -> DateVerdict | None:
    """Deterministic REJECT when the quote's derived date contradicts the value.

    Returns ``None`` (leave the claim to the model) for every non-date
    predicate and for every date claim whose value agrees with the value
    the quote itself derives. ``text`` is accepted for signature symmetry
    with the other deterministic policies; the derivation reads the quote
    span only — a value the quote span contradicts is wrong wherever the
    rest of the window sits.
    """
    del text  # policy scope is the quote span; see docstring
    if rule is None or rule.unit_kind != "date":
        return None
    predicate = rule.predicate or view.predicate
    # Lazy import: the derivation lives with extraction (single parser,
    # never copied here) and importing it at module load would drag the
    # extraction package into every verifier import cycle.
    from fmd.extract.validate import _date_derived_value

    derived = _date_derived_value(view.quote or "", view.quote or "", predicate)
    if predicate in _SITTING_PREDICATES:
        return _sitting_verdict(view, predicate, derived)
    if derived.reason is not None:
        return DateVerdict(
            status="rejected",
            verdict="contradicted",
            reason=f"date_value_unparseable:{predicate}",
            derived_from=derived.date_text or None,
        )
    expected = derived.value
    if _values_match(view.value, expected):
        return None
    return DateVerdict(
        status="rejected",
        verdict="contradicted",
        reason=f"date_value_mismatch:{predicate}:expected={expected}",
        derived_from=derived.date_text or None,
    )


def _sitting_verdict(view: ClaimView, predicate: str, derived: Any) -> DateVerdict | None:
    """The plural date shape: ISO list required, every printed date kept."""
    value = view.value
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return DateVerdict(
            status="rejected",
            verdict="wrong_field",
            reason=f"date_value_shape_not_date_list:{predicate}",
            derived_from=derived.date_text or None,
        )
    if derived.reason is not None:
        return DateVerdict(
            status="rejected",
            verdict="contradicted",
            reason=f"date_value_unparseable:{predicate}",
            derived_from=derived.date_text or None,
        )
    expected = derived.value
    if list(value) == list(expected):
        return None
    return DateVerdict(
        status="rejected",
        verdict="contradicted",
        reason=f"date_value_mismatch:{predicate}:expected={','.join(expected)}",
        derived_from=derived.date_text or None,
    )


def _values_match(claimed: Any, expected: Any) -> bool:
    """Exact-match date values, instant-aware.

    A printed time derives the equivalent UTC instant; compare instants as
    instants (``Z`` vs ``+00:00`` spellings of the same moment agree) and
    everything else as the exact printed/derived string. A bare date never
    matches an instant: extraction stores the instant for time-printed
    spans, so a plain-date claim against a time-printed quote is a wrong
    derivation, not a spelling variant.
    """
    if claimed is None or expected is None:
        return False
    claimed_text = str(claimed).strip()
    expected_text = str(expected).strip()
    if claimed_text == expected_text:
        return True
    if "T" in claimed_text and "T" in expected_text:
        claimed_instant = _parse_instant(claimed_text)
        expected_instant = _parse_instant(expected_text)
        return (
            claimed_instant is not None
            and expected_instant is not None
            and claimed_instant == expected_instant
        )
    return False


def _parse_instant(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
