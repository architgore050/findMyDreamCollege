"""Exact duration arithmetic for ``months`` fields (deterministic verifier policy).

The verifier is a judgement pass: it never sees the claimed value and never
emits one. That contract breaks down for a months field whose quote prints its
duration in years ("Duration: four years"): the extraction already converted it
to 48 months deterministically, but the model is asked to judge a months field
against a years quote and rejects it as not stating months.

This module is the deterministic policy for that one shape. It reads the
quote, converts an exact year/half-year expression to months, and compares the
result with the claim's value (which stays out of the model payload):

* an exact expression that equals the claim -> supported, and the printed
  expression is recorded as ``derived_from`` on the decision;
* an exact expression that does not equal the claim -> rejected (the printed
  arithmetic and the claimed number disagree);
* an approximate expression ("about four years") or a range without a single
  value -> rejected (an approximate source cannot support an exact number);
* anything else (a quote already in months, no duration at all) -> no opinion,
  the model judges as before.

Claims are append-only (AGENTS.md invariant 8), so the conversion is recorded
on the verification notes (``derived_from``), never on the claim's qualifier.

The number vocabulary is kept local on purpose: the verifier is a separate
pass with its own prompt contract and must not depend on the extractor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from fmd.score.predicates import PredicateRuleView
from fmd.verify.types import ClaimView

__all__ = ["DurationReading", "DurationVerdict", "duration_verdict", "read_duration"]

#: English number words a duration can print (same vocabulary the extractor
#: reads, repeated here so the verifier does not import the extractor).
_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_YEAR_WORDS = frozenset({"year", "years", "yr", "yrs"})
_MONTH_WORDS = frozenset({"month", "months", "mo", "mos"})
_HALF_WORDS = frozenset({"half"})
_CONNECTOR_WORDS = frozenset({"a", "an", "and", "of", "the", "completed", "duration", "total"})

_TOKEN = re.compile(
    r"(?P<number>\d+(?:\.\d+)?)"
    r"|(?P<word>[^\W\d_]+)"
    r"|(?P<dash>[-–—])"
    r"|(?P<mark>[~≈+])"
)
_MIXED_FRACTION = re.compile(r"\b(\d+)\s+(\d+)\s*/\s*(\d+)\b")
_FRACTION = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")

#: Wording that makes a printed duration approximate rather than exact.
_APPROX_WORD = (
    r"(?:about|approximately|approx\.?|around|nearly|roughly|almost|circa|over|"
    r"under|more\s+than|less\s+than|at\s+least|at\s+most|up\s+to|minimum|maximum|"
    r"min|max|exceeding|some)"
)
_PREFIX_APPROX = re.compile(rf"(?i)(?:\b{_APPROX_WORD}\b|[~≈]|\d\s*\+)[\s(:,;.\-]*$")
#: A range whose left endpoint precedes the first unit-bearing number ("3-4
#: years", "3 to 4 years", "between 3 and 4 years").
_PREFIX_RANGE = re.compile(r"(?i)\d\s*(?:[-–]|to|or|and)\s*$")
_SUFFIX_APPROX = re.compile(
    rf"(?i)^[\s(:,;.\-]*(?:\+|{_APPROX_WORD}\b|or\s+(?:more|less|above|below)|"
    r"and\s+(?:above|below)|to\s+\d|[-–]\s*\d|onwards?)"
)
_IN_SPAN_APPROX = re.compile(rf"(?i)\b{_APPROX_WORD}\b|[~≈]")
#: A range between two numbers ("3-4 years", "3 to 4 years", "3 or 4 years")
#: or a bound marker ("4+ years") is not a single value.
_IN_SPAN_RANGE = re.compile(r"(?i)\d\s*(?:[-–]|to|or)\s*\d|\+")


@dataclass(frozen=True)
class DurationReading:
    """One duration expression read from a quote.

    ``months`` is the exact total in months, or ``None`` when the expression is
    not exact (``reason`` says why). ``printed`` is the verbatim expression the
    reading came from, kept for review.
    """

    months: int | None
    printed: str
    reason: str | None = None

    @property
    def exact(self) -> bool:
        return self.months is not None


@dataclass(frozen=True)
class DurationVerdict:
    """The deterministic decision for one claim, before any model verdict."""

    status: Literal["supported", "rejected"]
    verdict: str
    reason: str
    derived_from: str | None = None


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    start: int
    end: int
    value: float = 0.0


@dataclass(frozen=True)
class _Component:
    """One number+unit pair ("4 years", "half year") inside a quote."""

    unit: str
    months: float
    start: int
    end: int


def read_duration(quote: str) -> DurationReading | None:
    """Read the exact months total of a year/half-year expression, if any.

    Returns ``None`` when the quote states no duration or states it only in
    months (nothing to convert, so the model keeps judging it as before). A
    year expression that is approximate, a range, or inexact in months returns
    a reading with ``months=None``.
    """
    text = _normalise(quote or "")
    tokens = _tokenise(text)
    components = [
        component
        for index, token in enumerate(tokens)
        if token.kind in {"year", "month"}
        if (component := _read_component(tokens, index)) is not None
    ]
    if not components or not any(component.unit == "year" for component in components):
        return None
    printed = " ".join(text[components[0].start : components[-1].end].split())
    if _ambiguous(text, components):
        return DurationReading(months=None, printed=printed, reason="approximate_or_range")
    values = [component.months for component in components]
    full = [value for value in values if value >= 12]
    small = [value for value in values if value < 12]
    if len(set(full)) > 1:
        # Two different full values ("3 years and 1 year", "3-4 years"): the
        # quote does not state one duration.
        return DurationReading(months=None, printed=printed, reason="multiple_values")
    total = sum(set(full)) + sum(small)
    if total <= 0 or abs(total - round(total)) > 1e-9:
        return DurationReading(months=None, printed=printed, reason="inexact")
    return DurationReading(months=int(round(total)), printed=printed)


def duration_verdict(
    view: ClaimView, rule: PredicateRuleView | None, *, text: str | None = None
) -> DurationVerdict | None:
    """The deterministic policy for one claim, or ``None`` to leave it to the model.

    Only a ``months`` field whose quote prints a year expression is decided
    here. The claimed value is compared in this function and never travels to
    the model payload.

    Composite-evasion guard (extract derivation v10, doc208): when the
    document ``text`` is supplied and the claim's span is immediately
    followed within its sentence by an internship component joined with
    ``&``/``and`` or ``followed by`` (``three years followed by compulsory
    6 months rotatory internship``), the sub-span quote states no total —
    extraction refuses that shape coded, and the policy rejects here too
    instead of auto-supporting the sub-span's conversion. The
    ``including`` form states its total, so it never fires this guard.
    Without ``text`` there is no sentence to look at and the guard cannot
    fire.
    """
    if rule is None or rule.unit_kind != "months":
        return None
    if text and _followed_by_internship_component(text, view):
        reading = read_duration(view.quote or "")
        return DurationVerdict(
            status="rejected",
            verdict="contradicted",
            reason=f"duration_composite_internship:{rule.predicate}",
            derived_from=reading.printed if reading is not None else None,
        )
    reading = read_duration(view.quote or "")
    if reading is None:
        return None
    if reading.months is None:
        return DurationVerdict(
            status="rejected",
            verdict="contradicted",
            reason=f"duration_expression_ambiguous:{rule.predicate}",
            derived_from=reading.printed,
        )
    claimed = _claimed_months(view.value)
    if claimed is None:
        return None
    if abs(claimed - reading.months) < 1e-9:
        return DurationVerdict(
            status="supported",
            verdict="supported",
            reason=f"duration_unit_conversion:{rule.predicate}",
            derived_from=reading.printed,
        )
    return DurationVerdict(
        status="rejected",
        verdict="contradicted",
        reason=f"duration_conversion_mismatch:{rule.predicate}",
        derived_from=reading.printed,
    )


# --------------------------------------------------------------------------- internals


def _normalise(text: str) -> str:
    """Spell printed fractions as decimals so one number grammar reads them."""
    text = text.replace("½", " 1/2 ")
    text = _MIXED_FRACTION.sub(_mixed_fraction, text)
    return _FRACTION.sub(_fraction, text)


def _mixed_fraction(match: re.Match[str]) -> str:
    whole, numerator, denominator = (int(part) for part in match.groups())
    if denominator == 0:
        return match.group(0)
    return f" {whole + numerator / denominator} "


def _fraction(match: re.Match[str]) -> str:
    numerator, denominator = (int(part) for part in match.groups())
    if denominator == 0:
        return match.group(0)
    return f" {numerator / denominator} "


def _tokenise(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    for match in _TOKEN.finditer(text):
        raw = match.group(0)
        value = 0.0
        if match.lastgroup == "number":
            kind, value = "number", float(raw)
        elif match.lastgroup == "dash":
            kind = "dash"
        elif match.lastgroup == "mark":
            kind = "mark"
        else:
            word = raw.lower()
            if word in _YEAR_WORDS:
                kind = "year"
            elif word in _MONTH_WORDS:
                kind = "month"
            elif word in _HALF_WORDS:
                kind = "half"
            elif word in _NUMBER_WORDS:
                kind, value = "word_number", float(_NUMBER_WORDS[word])
            elif word == "hundred":
                kind = "word_number"
            elif word in _CONNECTOR_WORDS:
                kind = "connector"
            else:
                kind = "other"
        tokens.append(_Token(kind, raw, match.start(), match.end(), value))
    return tokens


def _word_group(tokens: list[_Token], index: int) -> tuple[float, int]:
    """Value and first index of the consecutive number words ending at ``index``."""
    start = index
    while start - 1 >= 0 and tokens[start - 1].kind == "word_number":
        start -= 1
    current = 0.0
    for token in tokens[start : index + 1]:
        word = token.text.lower()
        if word == "hundred":
            current = (current or 1.0) * 100
        else:
            current += _NUMBER_WORDS[word]
    return current, start


def _read_component(tokens: list[_Token], unit_index: int) -> _Component | None:
    """The number that belongs to the unit at ``unit_index``, if one does."""
    unit = tokens[unit_index].kind
    factor = 12.0 if unit == "year" else 1.0
    total = 0.0
    first = unit_index
    saw_number = saw_half = saw_article = False
    index = unit_index - 1
    while index >= 0:
        token = tokens[index]
        if token.kind == "half":
            total += 0.5
            saw_half = True
            first = index
            index -= 1
            continue
        if token.kind == "number":
            total += token.value
            saw_number = True
            first = index
            break
        if token.kind == "word_number":
            value, first = _word_group(tokens, index)
            total += value
            saw_number = True
            break
        if token.kind == "connector":
            if token.text.lower() in {"a", "an"}:
                saw_article = True
                first = index
            index -= 1
            continue
        if token.kind in {"dash", "mark"}:
            # "4-year", "4+ years": the punctuation joins the number to the
            # unit; the range/approximation check reads it from the span.
            index -= 1
            continue
        break
    if not saw_number and not saw_half:
        if not saw_article:
            return None
        total = 1.0
    months = total * factor
    if months <= 0:
        return None
    return _Component(
        unit=unit, months=months, start=tokens[first].start, end=tokens[unit_index].end
    )


def _ambiguous(text: str, components: list[_Component]) -> bool:
    first, last = components[0], components[-1]
    prefix = text[: first.start]
    if _PREFIX_APPROX.search(prefix) or _PREFIX_RANGE.search(prefix):
        return True
    if _SUFFIX_APPROX.search(text[last.end :]):
        return True
    span = text[first.start : last.end]
    if _IN_SPAN_APPROX.search(span):
        return True
    return bool(_IN_SPAN_RANGE.search(span))


_COMPONENT_IN_TAIL = re.compile(
    r"(?:\d+(?:\.\d+)?|[^\W\d_]+)\s*(?:years?|yrs?|months?|mos?)\b[^.;]*\binternship\b", re.I
)


def _followed_by_internship_component(text: str, view: ClaimView) -> bool:
    """True when the span's own sentence continues into an internship part.

    The sentence runs from the claim span's end to the next ``.``/``;`` in
    the document; only a composite trigger opening that continuation
    (``followed by …``, ``& …``, ``including …``) naming a number+unit
    component labelled internship counts. A later sentence never fires.
    """
    end = view.char_end
    if end <= 0 or end > len(text):
        return False
    terminator = re.search(r"[.;]", text[end:])
    sentence_end = end + terminator.start() if terminator is not None else len(text)
    rest = text[end:sentence_end]
    # The ``including`` form is NOT an evasion: extraction's composite
    # grammar states the total includes the component, so the sub-span's
    # conversion (``four years`` -> 48) is the stated total and the policy
    # may support it. Only the ambiguous joins (``&`` / ``followed by``)
    # refuse, mirroring extraction exactly.
    if re.match(r"\s*(?:&|and)\s+", rest, re.I) or re.match(r"\s+followed\s+by\s+", rest, re.I):
        return _COMPONENT_IN_TAIL.search(rest) is not None
    return False


def _claimed_months(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None
