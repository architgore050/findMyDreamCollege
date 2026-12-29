"""Deterministic money-evidence acceptance for the verifier (policy v8 era).

The measured failure (doc301 claim 2699): a tuition amount whose currency was
borrowed deterministically from the document's single ``Rs.`` token and whose
period came from a sibling span ~1272 chars away was false-rejected. The LLM
path widened its window to the evidence spans, discarded the widening when
the distance exceeded ``window_chars``, and then judged quote-only — while
the prompt's top rules said nothing outside the window is evidence. The
derivation's evidence was already on the claim qualifier; the verifier just
never checked it deterministically.

This module is that check, mirroring :mod:`fmd.verify.duration`: before any
model call, a money claim carrying borrowed-currency evidence
(``currency_source`` in {``document_single_token``, ``document``,
``sibling:<predicate>``} with its verbatim token + span on the qualifier)
AND period evidence (``period_source`` with a parsing period token, or a
period token inside the quote span) is supported when every printed fact
verifies against the extraction text:

* the currency token text slices exactly at its cited span
  (``text[start:end] == currency_token``) and is a recognised currency token;
* the claimed amount parses and is printed in the quote (a printed magnitude
  word applied, lakh/crore scale as extraction derives them);
* the period parses (sibling token slices at its span when a span is
  carried, or a period word inside the quote span).

Anything failing a check falls through to the LLM verifier unchanged — this
policy only ever *accepts* on positive printed evidence, never rejects.
No model call is spent on a deterministic pass, and the evidence travels on
the decision notes (``money_evidence``) so the verdict stays reconstructable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from fmd.score.predicates import PredicateRuleView
from fmd.verify.types import ClaimView

__all__ = ["MoneyVerdict", "money_evidence_verdict", "parse_period"]

#: Borrowed-currency sources stamped by extraction (verify policy v8): the
#: currency was not printed inside the quote span, so span-local absence
#: beside a verified borrowed token is not rejection grounds.
_BORROWED_CURRENCY_SOURCES = frozenset({"document_single_token", "document"})

_CURRENCY_TOKEN = re.compile(
    r"₹|\$|£|€|(?i:rs\.?|inr|rupees?|usd|gbp|eur)"
    r"|रूपये|रुपये|रूपया|रुपया|रू\.?0?|रु\.?0?",
    re.I,
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_MAGNITUDES: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"(?i)\b(?:lakh|lakhs|lac|lacs)\b|लाखों|लाख"), 100_000.0),
    (re.compile(r"(?i)\b(?:crore|crores)\b|करोड़ों|करोड़"), 10_000_000.0),
    (re.compile(r"(?i)\b(?:million|millions)\b"), 1_000_000.0),
    (re.compile(r"(?i)\b(?:billion|billions)\b"), 1_000_000_000.0),
    (re.compile(r"(?i)\bthousand\b"), 1_000.0),
)

#: Period vocabulary, kept local (the verifier does not import the extractor):
#: the same printed words extraction's period parser reads, plus the bare
#: ``fee.period`` sibling vocabulary (``year`` | ``semester`` | ``month``).
_PERIOD_BARE = {"year": "per_year", "semester": "per_semester", "month": "per_month"}
_PERIOD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "per_semester",
        re.compile(r"per\s*semester|semester|/\s*sem\b|सेमेस्टर", re.I),
    ),
    (
        "per_month",
        re.compile(r"per\s*month|monthly|/\s*month\b|मासिक|(?<![\w])माह", re.I),
    ),
    (
        "per_year",
        re.compile(
            r"per\s*annum|per\s*year|annually|annual|/\s*year\b|\ba\s+year\b"
            r"|first[-\s]?year|वर्ष",
            re.I,
        ),
    ),
    (
        "one_time",
        re.compile(r"one[-\s]?time|registration\s+fee|application\s+fee", re.I),
    ),
)


@dataclass(frozen=True)
class MoneyVerdict:
    """The deterministic decision for one claim, before any model verdict."""

    status: Literal["supported"]
    verdict: str
    reason: str
    #: Structured derivation evidence carried onto the verification notes:
    #: currency source/token/span + period source/token/span + parsed period.
    money_evidence: dict[str, Any]


def parse_period(text: str | None) -> str | None:
    """The canonical claim period a printed fragment names, or ``None``."""
    if not text:
        return None
    bare = _PERIOD_BARE.get(text.strip().casefold().rstrip("."))
    if bare is not None:
        return bare
    for canonical, pattern in _PERIOD_PATTERNS:
        if pattern.search(text):
            return canonical
    return None


def money_evidence_verdict(
    view: ClaimView, rule: PredicateRuleView | None, *, text: str | None = None
) -> MoneyVerdict | None:
    """Supported when borrowed money evidence verifies, else ``None``.

    ``None`` (fall through to the LLM verifier unchanged) is returned for
    every non-money claim, every claim without borrowed-currency evidence,
    and every evidence check that does not positively verify — a span whose
    slice is not the cited token, an amount the quote does not print, a
    period that does not parse, a multi-token claim with no single borrowed
    token. This policy never rejects.
    """
    if not text:
        return None
    if rule is not None:
        if rule.unit_kind != "money":
            return None
    elif view.expected != "money+period":
        return None
    source = view.currency_source or ""
    if source not in _BORROWED_CURRENCY_SOURCES and not source.startswith("sibling:"):
        return None
    token = view.currency_token
    span = view.currency_span
    if not token or span is None:
        return None
    lo, hi = span
    if lo < 0 or hi > len(text) or hi <= lo or text[lo:hi] != token:
        return None
    if _CURRENCY_TOKEN.fullmatch(token.strip()) is None:
        return None
    amount = _claimed_amount(view.value)
    if amount is None or not _quote_prints_amount(view.quote or "", amount):
        return None
    period, period_token = _period_evidence(view, text)
    if period is None:
        return None
    evidence: dict[str, Any] = {
        "currency_source": source,
        "currency_token": token,
        "currency_span": [lo, hi],
        "period_source": view.period_source,
        "period_token": period_token,
        "period_span": list(view.period_span) if view.period_span is not None else None,
        "period": period,
        "amount": int(amount) if float(amount).is_integer() else amount,
    }
    return MoneyVerdict(
        status="supported",
        verdict="supported",
        reason=f"money_evidence:{view.predicate}",
        money_evidence=evidence,
    )


def _period_evidence(view: ClaimView, text: str) -> tuple[str | None, str | None]:
    """``(canonical period, token)`` from the sibling evidence or the span.

    Sibling evidence requires ``period_source`` present plus a period token
    that parses — and that slices exactly at its cited span when one is
    carried. Otherwise a period word printed inside the quote span itself
    is the evidence. Neither shape means no deterministic period.
    """
    if view.period_source and view.period_token:
        if view.period_span is not None:
            lo, hi = view.period_span
            if lo < 0 or hi > len(text) or hi <= lo or text[lo:hi] != view.period_token:
                return None, None
        period = parse_period(view.period_token)
        if period is not None:
            return period, view.period_token
    period = parse_period(view.quote or "")
    if period is not None:
        return period, view.period_token
    return None, None


def _claimed_amount(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace(",", ""))
        except ValueError:
            return None
    return None


def _quote_prints_amount(quote: str, amount: float) -> bool:
    """True when the quote prints ``amount`` (magnitude word applied)."""
    factor = 1.0
    for pattern, multiplier in _MAGNITUDES:
        if pattern.search(quote):
            factor = multiplier
            break
    for match in _NUMBER.finditer(quote):
        try:
            printed = float(match.group(0).replace(",", ""))
        except ValueError:  # pragma: no cover - regex shape is numeric
            continue
        if abs(printed - amount) < 1e-9 or abs(printed * factor - amount) < 1e-9:
            return True
    return False
