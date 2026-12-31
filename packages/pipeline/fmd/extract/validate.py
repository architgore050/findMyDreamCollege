"""Validation gates for extracted claims (brief §9).

The model emits a **quote**, never a number and never an offset. This module
turns that quote into a claim deterministically:

1. **Resolve the span.** Exact occurrence first; if absent, canonicalise both
   sides (NFKC, unified quotes/dashes, Devanagari digits to ASCII, ``₹``/``Rs.``/
   ``Rs``/``INR``/``rupees`` to ``INR``, legacy-font bracket glyphs (``¼``/``½``)
   to parentheses, Indian digit grouping removed, whitespace collapsed) and
   retry. Only a **unique** occurrence is accepted. Several
   matches are disambiguated deterministically, narrowest scope first, and the
   chosen scope is recorded on the claim (W7 span-scope):

   * ``unique`` — the quote occurs exactly once document-wide
     (``resolution_scope: document``);
   * ``unique_row`` — no context was supplied, but exactly one table row
     holds exactly one occurrence of the quote (``resolution_scope: row``;
     the row identity is recorded);
   * ``table_row`` — the quote is a label+value pair the table prints in
     separate cells, so it never occurs contiguously: exactly one row prints
     the quote's cells in order and the row's numeric value cell occurs once
     in that row. The published quote is the verbatim value cell (never the
     composed quote) and the row identity is recorded (``resolution_scope:
     row``);
   * ``context_row`` — the quote is ambiguous but exactly one of its
     occurrences lies inside the table block whose anchor cell is the context
     (a block is the run of rows under one institute/heading cell, built from
     the acquisition table cells when available) (``resolution_scope: row``).
     A composite context (``"Tuition Fee / English / SEMESTER I"``) is split
     on ``/``, ``,`` and ``|``; each part is matched against anchor cells and
     column headers and the block with the most matching parts wins;
   * ``context_window`` — no table matched, but one occurrence of the quote
     lies on the same line as, or within ``CONTEXT_WINDOW_CHARS`` of, an
     occurrence of the context. When several pairs qualify the nearest wins:
     same line, then smallest distance, then same sentence; the criterion
     that decided is recorded as ``window_tie_break`` (``resolution_scope:
     row``);
   * ``unique_page`` — no row context was supplied, the quote is ambiguous
     document-wide, but exactly one **page** holds exactly one occurrence
     (``resolution_scope: page``; the page number is recorded). Lines that
     repeat across a large fraction of pages (running headers/footers) are
     boilerplate and never count as page-rung hits;
   * ``unique_section`` — no page qualifies, but exactly one **section**
     holds exactly one occurrence (``resolution_scope: section``; the heading
     is recorded, plus the W8 breadcrumb ``section_path`` — the root→leaf
     chain of heading titles from the document's outline tree, or the flat
     heuristic blocks when the document has no tree);
   * ``value_neutral`` — the ladder found no unique scope, but the field is a
     text field whose value is occurrence-independent: every occurrence parses
     to the same value. One occurrence is chosen deterministically by scope
     (fewest occurrences per scope instance, then earliest occurrence) and the
     choice is recorded as ``value_neutral``. Numeric fields never take this
     route: the same digits can mean different things in different
     rows/columns;
   * ``none`` — nothing disambiguated; the field abstains.

   A context that names a real table block but does not contain the quote is a
   contradiction and is rejected, never retried against a looser window. The
   same holds for a context that occurs in the document but fails to
   disambiguate. Only a context that matches **nothing** (no table anchor, no
   column header, no occurrence of any of its parts) is treated as absent: the
   ladder then continues to page/section and records ``context_unmatched`` on
   the claim. Two occurrences that share the narrowest qualifying scope cancel
   out for value-uncertain fields: two pages or two sections each holding one
   occurrence leave the claim UNKNOWN. Zero matches get exactly one repair
   pass (strip edge punctuation / take the longest line) and then abstain.
2. **Derive the value.** The resolved span is parsed by a type-specific parser
   (count, money+period, percentage, integer, date, grade, boolean, text). No
   model-supplied number, unit or conversion is ever trusted. A money span is
   parsed only when it prints exactly one amount: its currency may come from
   the span, the table column header, a same-page caption, or the document-level
   currency sibling (recorded as ``currency_source``); a printed magnitude
   (``lakh``, ``LPA``) is applied only when unambiguous and recorded as
   ``magnitude``; two distinct printed amounts reject as ``ambiguous_money``
   instead of silently taking the first.
3. **Apply semantic guards** that are independent of the model: a salary must
   carry a printed period, a rate's numerator cannot exceed its denominator, a
   placement rate cannot exceed 100%, placements cannot exceed eligible
   students, seat quotas cannot exceed the sanctioned total, and admitted
   students cannot exceed the sanctioned intake. Every money field must end up
   with a currency and a period **on the claim itself**: the period may come
   from the field's own span or from the document-level period sibling named by
   ``FieldSpec.period_source`` (``fee.period``, ``placement.salary_period``) —
   never from a default. A money claim that still has no period is rejected.

Provenance stays absolute: ``char_start``/``char_end`` are offsets into the
canonical document text whatever scope resolved the span — scope affects
uniqueness only, never the span's location.

A claim is rejected, never silently fixed. Rejections and per-field outcomes
(``resolved``, ``ambiguous``, ``unresolved``, ``rejected_guard:<name>``) are
structured so the review console can render them verbatim.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import Any, Literal

import yaml

from fmd.db.repositories import ClaimCreate
from fmd.er.config import DEFAULT_LEXICON
from fmd.extract.schemas.base import ExtractedField, FamilyDocument, FieldSpec, JsonScalar
from fmd.recognition import (
    GRADE_TOKEN,
    RECOGNITION_PREDICATES,
    grade_token,
    parse_recognition_value,
)

logger = logging.getLogger(__name__)

BANDS_YAML = Path(__file__).with_name("bands.yaml")
REWRITE_CONFIDENCE_PENALTY = 0.95

#: Version of the deterministic derivation in this module (span resolution,
#: value/unit derivation, semantic guards). Bump it whenever that derivation
#: changes semantics: it is stamped on every extraction row
#: (``structure_json["derivation_version"]``) and is part of the resume key
#: alongside tool/prompt/model/schema, so a derivation change re-extracts
#: instead of silently reusing claims derived by the old code. Rows written
#: before the stamp existed carry no value and are stale exactly once.
#: "2" is the first bump: it invalidates every pre-stamp extraction (the
#: whitespace-rung / currency-context fixes changed this module without
#: touching the old resume key, so live docs stayed stuck on run-#1 output).
#: "3": parenthetical duration restatements, half-year forms, glued
#: digit-unit forms ("4Years") in the duration grammar below.
#: "4": the deterministic affiliated_university neighbourhood guard.
#: "5": predicate-aware date derivation — registration_opens takes the
#: first date in a span, registration_closes the last, and every other
#: date predicate refuses coded a multi-date span instead of silently
#: taking the first (claim 2346 derived the OPENS date for closes).
#: "6": attempted-field supersession — a re-extraction retires stale
#: predecessors for every field it ATTEMPTED (any outcome), not only the
#: predicates it emitted, so a derivation change cannot leave a wrong
#: live claim behind merely because the new pass rejected that field.
#: "7": registration neighbourhood guards — a scrutiny-fee window
#: (``scrutiny_window``) and a counselling-schedule window quoted while
#: ``exam_name`` abstained (``counselling_schedule_without_exam_name``)
#: reject the registration/fee predicates coded instead of publishing
#: dates/fees the span's own wording never owned.
#: "8": the counselling cross-guard fires at real distances — when
#: ``exam_name`` abstained, a counselling token within the ±200
#: neighbourhood alone suffices (no schedule word required beside it),
#: and a counselling schedule/allotment heading in the document head
#: region (first ``COUNSELLING_HEAD_CHARS`` chars) counts as schedule
#: evidence for the window (doc29: heading 312–612 chars before the
#: date spans, intervening table rows between).
#: "9": the cycle_year weak-span guard sees OCR-spaced slashes — spaces
#: around the slash in ``/ 2026/ 43115`` (2472/2479 shapes) and before
#: the year in ``… /2026`` (2488 shape) no longer evade the file-reference
#: prongs; the academic-year/session ±200 rescue is unchanged.
#: "10": composite-duration evasion closes — a duration span immediately
#: followed in its sentence by an internship component (``followed by …
#: internship``, ``& Y … internship``, ``including … internship``) is
#: routed through the composite grammar over the sentence-extended span
#: instead of single-value parsing the sub-span (doc208: "three years"
#: before "followed by compulsory 6 months rotatory internship" refuses
#: coded exactly like the full ``&`` shape, internship still captures);
#: and conversion-glued number words (``offour`` = "of" + "four", doc204)
#: parse derivation-side with span offsets unchanged. The cycle_year
#: weak-span guard also walks path segments over combining marks (doc214
#: Devanagari file-ref) and refuses bare years in batch-list contexts
#: (``(2025 Batch)`` / ``Batch 2023`` row labels) with no cycle wording
#: nearby. The counselling cross-guard also covers ``exam.fee`` (doc450
#: demand-draft shape; scrutiny already did), and Devanagari magnitude
#: words (लाख/करोड़) scale money amounts instead of parsing as bare units.
#: A money span whose page/section scope prints no currency borrows the
#: document's single distinct token when it has exactly one
#: (``document_single_token``); multi-token documents still refuse.
#: "11": the ``exam.state`` guard requires a CANONICAL state token — a full
#: state name (English or Hindi) or a standard abbreviation from the single
#: vocabulary in ``config/countries.yaml``, matched as a standalone
#: whitespace/punctuation-delimited token, never as a substring of a
#: composite (doc351: the derived value ``राज.सरकार`` matched the
#: abbreviation ``राज.`` inside the signature-block composite and was
#: published; a non-canonical value now abstains coded, and an unrelated
#: Titlecase token never saves a specific value). The same bump carries
#: borrowed-money evidence onto the claim qualifier (the borrowed currency
#: token's verbatim text + span for ``document`` / ``document_single_token``
#: / ``sibling:`` sources, and the period sibling's printed span), so the
#: verifier judges the derivation's evidence instead of span-local absence
#: (doc301 claim 2610 shape).
#: "12": the counselling cross-guard's head prong fires regardless of the
#: ``exam_name`` outcome (docs 564/638 emitted the counselling title AS
#: ``exam_name``, bypassing the abstained gate; a counselling-schedule
#: heading in the document head now rejects registration dates and
#: ``exam.fee`` coded), and an admission demand-draft amount
#: (``प्रवेश राशि`` / demand draft with admission context) quoted as
#: ``exam.fee`` rejects coded (doc450 2622 shape).
#: "13": date tokens allow OCR spacing around slashes (``30 / 09/2026``
#: parses as 2026-09-30 for every date predicate sharing the parser), and
#: ``exam.sitting_dates`` derives the parsed ISO date list instead of the
#: raw prose sentence (claim 2619 shape; dateless prose refuses coded).
#: "14": non-exam sibling suppression — when ``exam_name`` abstained or was
#: guard-rejected AND the document head (first ``COUNSELLING_HEAD_CHARS``
#: chars, the counselling head family) prints non-examination notice
#: wording (recruitment / faculty / guest / reappointment, EN + Hindi;
#: docs 658/732/156 shapes), ALL sibling ``exam.*`` claims suppress coded
#: ``non_exam_document`` (2736/2738/2739/2745: guest-faculty and
#: reappointment notices emitting cycle/registration claims for an exam
#: that does not exist in the document).
#: "15": ``exam.cycle_year`` derives a typed value — a single-year span
#: (bare ``2026``, Hindi ``वर्ष-2025``, an exam title's year) yields the
#: int year (2666 shape: the raw ``वर्ष-2025`` string sat beside bare-year
#: siblings); a range form (``2026-27``) stays the printed string. Spans
#: are unchanged — only the derived value's type moves.
#: "16": ``exam.state`` requires BINDING context beside the canonical
#: token (verify-phase1 Fix 2): a state token inside an institution
#: name/address alone (council-adjective-only shape, claim 2753) no
#: longer certifies the state — the ±200 neighbourhood must also print
#: state↔exam binding wording (state-level/state-common-entrance
#: headers, conducted-by-the-state, `<State> entrance`, …), else the
#: claim abstains coded ``exam_state_unbound``. ``exam.scope`` values
#: must be canonical registry ``value_terms`` (national/state/…); an
#: institution name as the scope (claim 2117 shape) abstains coded
#: ``exam_scope_value_not_canonical``. Stale name-inference claims from
#: derivation 15 retire on re-extract.
#: "17": the binding vocabulary is now the single shared phrase list
#: ``EXAM_STATE_BINDING_PHRASES`` (mirrored verbatim in verify prompt
#: v10), and the looser v16 proximity/code-lookahead families are gone
#: (verify-phase2 Fix 3): a state token within 80 chars of any exam
#: word, or a state code with an exam word within 40 chars, no longer
#: binds — claims 1399/1465 (`Rajasthan` inside `Rajasthan University
#: of Health Sciences` over a counselling notice) shaped like a
#: board/institution heading over a separate exam-title line abstain
#: coded ``exam_state_unbound`` instead of passing on proximity.
#: NB: the phase2 dispatch named this bump 15->16; derivation 16 already
#: shipped in verify-phase1 Fix 2, so the tightening bump is 16->17.
#: "18": value-in-span containment (ARCH-10/CR-09, audit-fix W2-B) — a
#: row-scoped numeric claim whose value cell does not occur inside its
#: published span [char_start, char_end] now rejects coded
#: ``value_cell_outside_span`` instead of publishing a number absent from its
#: own quote (the ``_value_cell_for`` last-numeric fallback shape);
#: ``value_quote`` is validated against the same containment rule. The
#: documented >=0.95 fuzzy quote rung is restored alongside: a near-miss
#: quote at ratio >= ``FUZZY_THRESHOLD`` publishes the matched DOCUMENT
#: substring (mode ``fuzzy``), so every published span still resolves
#: exactly in the source text. The ``quote_requires`` guard scope likewise
#: drops the model's raw context (CR-36): only the resolved quote, resolved
#: row cells and a span-resolved context anchor count as guard evidence.
#: Stale rows re-extract under the new key.
DERIVATION_VERSION = "18"

RejectionReason = Literal[
    "missing_quote",
    "ambiguous_span",
    "unresolved_span",
    "uncertain_column_header",
    "unparseable_value",
    "unparseable_unit",
    "ambiguous_money",
    "missing_denominator",
    "missing_period",
    "out_of_band",
    "guard_violation",
    "institution_ambiguous",
    "value_cell_outside_span",
]

OutcomeKind = Literal["resolved", "ambiguous", "unresolved", "rejected", "abstained"]
Disambiguation = Literal[
    "unique",
    "unique_row",
    "context_row",
    "context_window",
    "table_row",
    "unique_page",
    "unique_section",
    "unique_window",
    "value_neutral",
    "fuzzy",
    "none",
]
#: How much of the document the resolver had to look at to make the quote
#: unique: the whole document, the originating chunk window, one table row,
#: one page, or one printed heading block. Recorded on the claim qualifier;
#: scope affects uniqueness only — the span's offsets stay absolute document
#: offsets.
ResolutionScope = Literal["document", "window", "row", "page", "section"]


# --------------------------------------------------------------------------- records


@dataclass(frozen=True)
class Band:
    minimum: float | None = None
    maximum: float | None = None

    def contains(self, value: float) -> bool:
        if self.minimum is not None and value < self.minimum:
            return False
        return not (self.maximum is not None and value > self.maximum)


@dataclass(frozen=True)
class Bands:
    units: frozenset[str]
    currencies: frozenset[str]
    ranges: dict[str, Band]

    @classmethod
    def load(cls, path: str | Path | None = None) -> Bands:
        source = Path(path) if path is not None else BANDS_YAML
        data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{source}: bands file must be a mapping")
        ranges: dict[str, Band] = {}
        for predicate, raw in (data.get("bands") or {}).items():
            if not isinstance(raw, dict):
                raise ValueError(f"{source}: band for {predicate!r} must be a mapping")
            ranges[str(predicate)] = Band(
                minimum=raw.get("min"),
                maximum=raw.get("max"),
            )
        return cls(
            units=frozenset(str(unit) for unit in data.get("units") or []),
            currencies=frozenset(str(unit) for unit in data.get("currencies") or []),
            ranges=ranges,
        )

    def band(self, predicate: str) -> Band | None:
        return self.ranges.get(predicate)


@dataclass(frozen=True)
class Rejection:
    field: str
    predicate: str | None
    reason: RejectionReason
    detail: str
    quote: str | None = None
    guard: str | None = None
    #: Trigger evidence for a guard rejection (``tokens`` / bounded
    #: neighbourhood ``excerpt`` / ``distance_chars`` from the span to the
    #: nearest trigger token, plus the span/token offsets), so the stored
    #: record is reconstructable without reopening the document. ``None``
    #: for non-guard rejections and for guards with no resolved span.
    guard_evidence: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "predicate": self.predicate,
            "reason": self.reason,
            "detail": self.detail,
            "quote": self.quote,
            "guard": self.guard,
            "guard_evidence": self.guard_evidence,
        }


@dataclass(frozen=True)
class SpanRewrite:
    field: str
    predicate: str
    original_quote: str
    corrected_quote: str
    before_start: int | None
    before_end: int | None
    after_start: int
    after_end: int
    ratio: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "predicate": self.predicate,
            "original_quote": self.original_quote,
            "corrected_quote": self.corrected_quote,
            "before_start": self.before_start,
            "before_end": self.before_end,
            "after_start": self.after_start,
            "after_end": self.after_end,
            "ratio": self.ratio,
        }


@dataclass(frozen=True)
class FieldOutcome:
    """One per-field result for the review console (never a score)."""

    field: str
    predicate: str
    outcome: str
    detail: str = ""
    quote: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    repaired: bool = False
    disambiguation: Disambiguation = "none"
    scope: ResolutionScope | None = None
    #: Structured abstain flag (``field``/``reason_code``/``reason_text``/
    #: ``pages_examined``) when the model explained an empty field. ``None`` is
    #: the legacy silent abstain and stays countable as "unflagged".
    abstain: dict[str, Any] | None = None
    #: Chunk window index on the chunked path (``None`` on a single pass).
    window: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "predicate": self.predicate,
            "outcome": self.outcome,
            "detail": self.detail,
            "quote": self.quote,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "repaired": self.repaired,
            "disambiguation": self.disambiguation,
            "scope": self.scope,
            "abstain": self.abstain,
            "window": self.window,
        }


@dataclass
class ValidationResult:
    claims: list[ClaimCreate] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)
    rewrites: list[SpanRewrite] = field(default_factory=list)
    outcomes: list[FieldOutcome] = field(default_factory=list)

    def rejection_summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rejection in self.rejections:
            counts[rejection.reason] = counts.get(rejection.reason, 0) + 1
        return counts

    def outcome_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for outcome in self.outcomes:
            key = outcome.outcome
            counts[key] = counts.get(key, 0) + 1
        return counts

    def flags(self) -> list[dict[str, Any]]:
        """Every structured abstain flag, in field order (empty when none)."""
        return [outcome.abstain for outcome in self.outcomes if outcome.abstain is not None]

    def flags_by_reason(self) -> dict[str, int]:
        """Count abstain flags by ``reason_code`` (the source-vs-pipeline split)."""
        counts: dict[str, int] = {}
        for flag in self.flags():
            reason = str(flag.get("reason_code") or "unclassified")
            counts[reason] = counts.get(reason, 0) + 1
        return dict(sorted(counts.items()))


# --------------------------------------------------------------------------- canonical text

_QUOTE_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2045": "[",
        "\u2046": "]",
        "\u2329": "<",
        "\u232a": ">",
        "\u00a0": " ",
        "\u202f": " ",
    }
)
#: Invisible formatting characters (zero-width space/joiners, BOM, soft
#: hyphen) print no content: dropping them from both sides lets a quote and its
#: document agree on what a human reads. Never an excuse for a visible
#: difference - a dropped/inserted letter still rejects.
_INVISIBLE = re.compile("[\u00ad\u200b\u200c\u200d\u2060\ufeff]")
_CURRENCY_TOKEN = re.compile(
    r"\u20b9|\brs\.?|\binr\b|\binr(?=\d)|\$|\u00a3|\u20ac|\b(?:usd|gbp|eur)\b|\brupees?\b"
    r"|(?<![\u0900-\u097f])(?:रूपये|रुपये|रूपया|रुपया)(?![\u0900-\u097f])"
    # Short Devanagari rupee abbreviations (रु / रू, optional dot): "रू0
    # 500/-", "रु. 500" and a caption "राशि (रू में)" are money. The
    # lookarounds refuse a token buried inside a Devanagari word ("रूप" =
    # form, "रुचि", "रूट" never match: a Devanagari letter follows).
    # A glued trailing 0 ("रू0 500/-") is a danda/OCR artifact adjacent to
    # the currency token, never an amount of zero: the first alternative
    # consumes that single 0 when no digit follows it, so the amount that
    # follows parses as the amount; "रू0500" keeps its digits (0 followed
    # by a digit is not consumed) and a bare "रू0" still refuses coded
    # downstream for lack of an amount. The 0-terminated alternative is
    # EXEMPT from the preceding-Devanagari lookbehind: conversion glues
    # the token to the previous word with no space ("शुल्करू0 500/-",
    # doc192), and the trailing 0 is itself the boundary — only the exact
    # token + 0 shape matches, so "रूप0"/"रुचि0" (a Devanagari letter
    # between token and 0) still never match. The bare-token alternative
    # below keeps its lookbehind.
    r"|(?:रू|रु)\.?(?:0(?![\d\u0900-\u097f]))"
    r"|(?<![\u0900-\u097f])(?:रू|रु)\.?(?![\u0900-\u097f])",
    re.I,
)
_CURRENCY_NAMES = {"\u20b9": "INR", "$": "USD", "\u00a3": "GBP", "\u20ac": "EUR"}
_CURRENCY_CODE = re.compile(r"\b(INR|USD|GBP|EUR|AUD|CAD|AED|SGD|JPY|CHF)\b")
_GROUPING_COMMA = re.compile(r"(?<=\d),(?=\d)")
_WHITESPACE = re.compile(r"\s+")
_MAGNITUDE = re.compile(
    r"\b(lakh|lakhs|lac|lacs|crore|crores|million|millions|billion|billions|thousand)\b"
    r"|लाखों|लाख|करोड़ों|करोड़",
    re.I,
)
#: Multiplier each printed magnitude word stands for. Scaling is applied only
#: when the span is unambiguous and the multiplier is recorded on the claim.
_MAGNITUDE_FACTORS = {
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "millions": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "billion": 1_000_000_000,
    "billions": 1_000_000_000,
    # Devanagari print of the same magnitudes (doc450: "रुपये 01 लाख का
    # डिमांड ड्राफ्ट" parsed as 1 INR before this entry existed).
    "लाख": 100_000,
    "लाखों": 100_000,
    "करोड़": 10_000_000,
    "करोड़ों": 10_000_000,
}
#: ``LPA`` is lakhs per annum: an INR magnitude, handled before period words
#: (``PA`` inside ``LPA`` is not "per annum" on its own).
_LPA = re.compile(r"\bLPA\b|\blakhs?\s+per\s+annum\b|\blacs?\s+per\s+annum\b", re.I)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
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
_NUMBER_WORD = re.compile(
    r"\b(?:" + "|".join(sorted({*_NUMBER_WORDS, "hundred"}, key=len, reverse=True)) + r")\b",
    re.I,
)
#: A number followed by one of these is a duration/rate/count, not money.
_NON_MONEY_UNIT_AFTER = re.compile(
    r"\s*(?:%|percent\b|years?\b|months?\b|semesters?\b|hours?\b|seats?\b|students?\b|days?\b)",
    re.I,
)
#: Printed duration units, matched against the resolved span. A span that
#: prints a unit different from the field's kind is a mismatch, never a
#: relabel ("1 year" is not "1 month"). Devanagari words are printed units
#: (वर्ष = year, माह = month, सेमेस्टर = semester), not a guess.
#: A duration unit may be glued to its digit ("4Years", "1year", "6mos"):
#: conversion prints numbers against units with no space (doc900/898
#: shapes). ``(?<![A-Za-z])`` lets a digit precede the unit while still
#: refusing a unit buried inside a longer word ("xyears" is not "years").
_DURATION_UNITS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("semesters", re.compile(r"(?<![A-Za-z])semesters?\b|सेमेस्टर", re.I)),
    ("months", re.compile(r"(?<![A-Za-z])months?\b|(?<![A-Za-z])mos?\b|माह|महीना|महीने", re.I)),
    ("years", re.compile(r"(?<![A-Za-z])years?\b|(?<![A-Za-z])yrs?\b|वर्ष", re.I)),
    ("weeks", re.compile(r"(?<![A-Za-z])weeks?\b|(?<![A-Za-z])wks?\b", re.I)),
    ("days", re.compile(r"(?<![A-Za-z])days?\b", re.I)),
    ("hours", re.compile(r"(?<![A-Za-z])hours?\b|(?<![A-Za-z])hrs?\b", re.I)),
)
#: Kinds whose span prints a duration unit that must agree with the field.
_DURATION_KINDS = frozenset({"months", "years", "hours"})
#: Exact, deterministic conversions applied at materialisation. A conversion
#: is arithmetic on printed evidence and is recorded on the claim; anything
#: not in this table is a mismatch, not a guess.
_DURATION_CONVERSIONS: dict[tuple[str, str], tuple[int, str]] = {
    ("years", "months"): (12, "years*12=months"),
}
#: A printed numeric range ("3-5 LPA", "30,000 to 50,000") is two amounts.
_RANGE_SEPARATOR = re.compile(r"\s*(?:-|to)\s*")
#: A caption that names the currency of the money below it: "Amount in Rs.",
#: "All amounts are in Indian rupees". Only an explicit ``in <currency>``
#: declaration counts; a stray currency elsewhere on the page is not a caption.
_CAPTION_CURRENCY = re.compile(
    r"\b(?:amounts?|fees?|figures?|values?|prices?|charges?|salary|salaries|package|stipend|money)\b"
    r"[^\n]{0,60}?\b(?:are\s+in|is\s+in|in)\b\s*(?:indian\s+)?"
    r"(?P<token>\u20b9|rs\.?|inr|rupees?|\$|\u00a3|\u20ac|usd|gbp|eur)",
    re.I,
)
#: The Hindi version of the same declaration: a fee-table header such as
#: "राशि (रूपये में)" ("amount (in rupees)") puts the currency *before* the
#: "in" word, so the English ``in <currency>`` order can never match it.
_CAPTION_CURRENCY_HI = re.compile(
    r"(?:राशि|शुल्क|फीस|फ़ीस|दर|रकम|भुगतान)[^\n]{0,40}?\(\s*"
    r"(?P<token>रूपये|रुपये|रूपया|रुपया|रू|रु)\s*\.?\s*(?:में\s*)?\)"
)
_PERCENT_RATIO = re.compile(r"(\d+(?:\.\d+)?)\s*(?:/|out\s+of)\s*(\d+(?:\.\d+)?)", re.I)
_PERCENT_MARK = re.compile(r"%|\bper\s*cent\b|\bpercent(?:age)?\b", re.I)
#: Wording that marks a quote as an issuer/record rather than a nearby
#: organisation mention: an issuing verb or a recognition/grade/validity noun.
#: Used by the orphan-body guard: a body with no grade/status/validity record
#: beside it is kept only when its own quote reads as an issuer.
_ISSUING_WORDING = re.compile(
    r"\b(?:accredit\w*|recogni[sz]\w*|approv\w*|affiliat\w*|issu\w*|award\w*|"
    r"grant\w*|grade|valid\w*|certif\w*|status)\b|मान्यता|प्रत्यायन|श्रेणी",
    re.I,
)

#: Explicit affiliation wording, the only neighbourhood evidence that may
#: support an ``affiliated_university`` claim: an ``affiliat*`` word
#: ("affiliated to/by/with X University", "affiliation: X University",
#: "X University affiliated college") or "under <Name> University" with a
#: capitalised name. A bare university name — the offering institution's
#: own name, a footer/header, a publisher imprint — contains neither and
#: is never affiliation evidence (doc200/doc204 shapes).
_AFFILIATION_WORDING = re.compile(r"\baffiliat\w*\b", re.I)
_AFFILIATION_UNDER = re.compile(r"\bunder\s+(?:[A-Z][A-Za-z.'’&-]*\s+){1,5}University\b")
#: Characters either side of a resolved affiliation span searched for the
#: explicit wording above: a row/line neighbourhood, not the whole
#: document (the same locality as ``CONTEXT_WINDOW_CHARS``).
AFFILIATION_NEIGHBOURHOOD_CHARS = 200

#: Characters either side of a resolved registration/fee span searched for
#: the scrutiny wording that owns the window instead (doc192/doc146
#: shapes): the quote is often a bare date/amount fragment with the
#: scrutiny-fee sentence ~1 sentence outside the span, so the schema's
#: quote-only rejects never fire. Same locality as the affiliation guard.
REGISTRATION_NEIGHBOURHOOD_CHARS = 200
#: Scrutiny tokens that mark a scrutiny-fee window. The English token
#: alone rejects (mirroring the schema's ``quote_rejects`` English
#: pattern); a Hindi token rejects only with ``शुल्क`` (fee) inside the
#: same neighbourhood (mirroring the Hindi quote patterns, widened from
#: the span to the neighbourhood).
_SCRUTINY_TOKEN = re.compile(r"(?i)\bscrutiny\b|स्कूटनी|स्क्यूटनी")
_SCRUTINY_ENGLISH = re.compile(r"(?i)\bscrutiny\b")
#: Admission demand-draft wording (derivation v12, doc450 2622 shape): an
#: amount demanded as a draft for admission/constituent-college joining
#: (``प्रवेश राशि``; ``रुपये 01 लाख का डिमांड ड्राफ्ट``) is an admission
#: payment, never the exam fee. Hindi ``प्रवेश राशि`` alone rejects; the
#: demand-draft token rejects only with admission/constituent context in
#: the same neighbourhood, so a genuine exam fee merely payable by draft
#: is untouched.
_ADMISSION_AMOUNT_HI = re.compile(r"प्रवेश\s+राशि")
_DEMAND_DRAFT_TOKEN = re.compile(r"(?i)\bdemand\s+draft\b|डिमांड\s+ड्राफ्ट")
_ADMISSION_DD_CONTEXT = re.compile(r"(?i)\badmission\b|\bconstituent\b")
#: Predicates a scrutiny window can never evidence: the registration
#: window and the exam fee (2427: the 500 scrutiny fee as ``exam.fee``).
_SCRUTINY_GUARD_PREDICATES = frozenset(
    {
        "exam.registration_opens",
        "exam.registration_closes",
        "exam_registration_opens",
        "exam_registration_closes",
        "exam.fee",
    }
)
#: Counselling wording (doc29 shape): when ``exam_name`` abstained, a
#: counselling token in the registration span's neighbourhood — or a
#: counselling schedule/allotment heading in the document head (below) —
#: marks the window as a counselling schedule, not an exam registration.
_COUNSELLING_WORD = re.compile(r"(?i)\b(?:counselling|counseling)\b|काउंसलिंग|काउन्सलिंग")
#: Document-head region for counselling-schedule evidence: doc29's heading
#: ("Counseling and Allotment Schedule", chars 452–495) sat 312/330 and
#: 594/612 chars before the opens/closes date spans (807/1089) with
#: intervening table rows, so neither the counselling nor the schedule
#: token was inside the ±200 neighbourhood of the closes span. A heading
#: in the first 1500 chars is the document's title/head zone — the
#: schedule evidence for the whole head table — which is why the head
#: region, not ±200, bounds this prong.
COUNSELLING_HEAD_CHARS = 1500
_SCHEDULE_HEAD_WORD = re.compile(r"(?i)\b(?:schedule|allotment|table)\b")
#: Non-examination head wording (derivation v14; docs 658/732/156 shapes):
#: a guest-faculty / recruitment / reappointment notice's head zone. The
#: same head region and the same ``exam_name``-failed precondition family
#: as the counselling head prong. The tokens are notice *phrases*, not
#: bare words: ``Faculty of Paramedical Sciences`` heading a genuine exam
#: notification is an institution name, never this shape, while
#: ``Guest Faculty Recruitment`` / ``faculty vacancy`` / reappointment
#: wording is. Hindi print: अतिथि शिक्षक (guest teacher), शिक्षक भर्ती
#: (teacher recruitment), पुनर्नियुक्ति (reappointment).
_NON_EXAM_HEAD_WORDING = re.compile(
    r"(?i)\bguest\s+(?:faculty|lecturer|lecturers|teacher|teachers|professor|professors|staff)\b"
    r"|\brecruitment\b|\bre-?appoint\w*\b"
    r"|\bfaculty\b[^.\n]{0,40}\b(?:recruitment|vacancy|vacancies|appointment|appointments|positions?|hiring)\b"
    r"|\b(?:recruitment|vacancy|vacancies|appointment|appointments|positions?)\b[^.\n]{0,40}\bfaculty\b"
    r"|अतिथि\s*(?:शिक्षक|संकाय|व्याख्याता|अध्यापक)"
    r"|पुनर्नियुक्ति|पुनः\s*नियुक्ति"
    r"|(?:शिक्षक|संकाय|अध्यापक)\s*भर्ती"
    r"|भर्ती\s*(?:सूचना|विज्ञप्ति)[^\n]{0,40}(?:शिक्षक|संकाय|अध्यापक)"
)
_REGISTRATION_DATE_PREDICATES = (
    "exam.registration_opens",
    "exam.registration_closes",
    "exam_registration_opens",
    "exam_registration_closes",
)
#: ``exam.cycle_year`` weak-span guard (2462/2458/2444 shapes): the quoted
#: year digits may be a substring of a longer compact number (the year
#: inside a document date ``12112026``) or a bare file-reference segment
#: (``/2026/43115``) — the value happened true, but the span never stated
#: a cycle. A standalone word-bounded year, an academic-year range
#: (``2026-27``, ``Academic Year-2026-27``) and the existing
#: value-neutral repeated-year resolution are unchanged. Characters
#: either side of the span searched for cycle wording (the file-ref
#: prong's rescue): the same ±200 locality as the other neighbourhood
#: guards. The vocabulary is the English academic-year/session phrasing
#: pin­ned in the prompts plus its Hindi print (``शैक्षणिक वर्ष`` /
#: ``सत्र``; ``वर्ष`` already anchors the period vocabulary above).
CYCLE_YEAR_NEIGHBOURHOOD_CHARS = 200
_CYCLE_WORDING = re.compile(r"(?i)\bacademic\s+year\b|\bsession\b|शैक्षणिक\s+वर्ष|सत्र")
#: Batch-list wording (2527/2533 shapes): a bare year beside "batch" is a
#: batch row label (``(2025 Batch)``, ``Batch 2023``), not a cycle — the
#: verifier rejected one such claim and supported another, so the guard
#: determinises it. The prong fires only in this context: a standalone
#: year with no batch wording (the value-neutral repeated-year resolution,
#: an exam title's year) is untouched.
_BATCH_WORDING = re.compile(r"(?i)\bbatch(?:es)?\b|बैच")
_DIGIT_RUN = re.compile(r"\d+")
#: Cap for guard-evidence excerpts in stored rejection records: the ±200
#: neighbourhood (400 chars + span) trimmed to this bound — the same
#: 500-char cap detail strings elsewhere use, so an incident record
#: stays a record, not a document copy.
GUARD_EVIDENCE_EXCERPT_CHARS = 500


def _span_neighbourhood(text: str, start: int, end: int, chars: int) -> str:
    """The ``±chars`` window around ``[start, end)`` in ``text``."""
    return text[max(0, start - chars) : min(len(text), end + chars)]


def _guard_evidence(
    text: str,
    start: int,
    end: int,
    tokens: list[tuple[str, int, int]],
    *,
    neighbourhood_chars: int = REGISTRATION_NEIGHBOURHOOD_CHARS,
    searched_for: list[str] | None = None,
) -> dict[str, Any]:
    """Trigger evidence for a guard rejection, bounded for stored records.

    ``tokens`` are ``(text, token_start, token_end)`` absolute occurrences
    of the wording that tripped the guard (empty when the guard fires on an
    absence). ``distance_chars`` is the gap from the span edge to the
    nearest token (0 when a token overlaps the span, ``None`` when there
    is no token): for a token before the span, ``start - token_end``.
    The excerpt is the ±200 neighbourhood around the span, trimmed to
    ``GUARD_EVIDENCE_EXCERPT_CHARS``. ``searched_for`` (absence-evidence
    guards only) records the token patterns that were searched for and
    not found, so the record is self-describing without the code.
    """
    lo = max(0, start - neighbourhood_chars)
    hi = min(len(text), end + neighbourhood_chars)
    excerpt = text[lo:hi][:GUARD_EVIDENCE_EXCERPT_CHARS]
    nearest: tuple[str, int, int] | None = None
    nearest_distance: int | None = None
    for token, token_start, token_end in tokens:
        if token_end <= start:
            distance = start - token_end
        elif token_start >= end:
            distance = token_start - end
        else:
            distance = 0
        if nearest_distance is None or distance < nearest_distance:
            nearest = (token, token_start, token_end)
            nearest_distance = distance
    seen: list[str] = []
    for token, _token_start, _token_end in tokens:
        if token not in seen:
            seen.append(token)
    evidence: dict[str, Any] = {
        "tokens": seen,
        "excerpt": excerpt,
        "distance_chars": nearest_distance,
        "span_char_start": start,
        "span_char_end": end,
        "token_char_start": nearest[1] if nearest is not None else None,
        "token_char_end": nearest[2] if nearest is not None else None,
    }
    if searched_for is not None:
        evidence["searched_for"] = list(searched_for)
    return evidence


def _cycle_year_weak_span(text: str, start: int, end: int) -> tuple[str, str, int, int] | None:
    """``(token, kind, token_start, token_end)`` if the span states no cycle.

    Kinds: ``embedded_digit_sequence`` — the digits overlapping the span
    are part of a longer (>=6 digits) run in the document that contains a
    plausible year (2462/2458: ``2026`` inside the compact date
    ``12112026``); ``file_reference`` — the year is a bare slash-joined
    path segment (``/2026/43115``, ``43115/2026``, ``files/2026``) with
    no academic-year/session wording in the ±200 neighbourhood (2444
    shape when the true phrase is nowhere near). OCR-spaced slashes
    (``/ 2026/ 43115``, ``… /2026``, ``files / 2026``) are the same shape
    with spaces around the slash: the segment checks allow ``\\s*``
    around it and walk back over spaces to the preceding segment, so
    spacing cannot evade the guard (2472 rescued by adjacent cycle
    wording, 2479/2488 rejected). A standalone word-bounded year and
    academic ranges (``2026-27``; its digit runs are 4 and 2, and the
    slash form ``2026/27`` ends in a 2-digit segment) match neither kind.
    ``bare_year_no_cycle_wording`` — a bare 4-digit year (not the range
    form) in a batch-list context (``(2025 Batch)``, ``Batch 2023``;
    2527/2533) with no cycle wording in the ±200 neighbourhood: a batch
    row label is not cycle evidence. Outside a batch context a bare
    standalone year is unchanged (genuine titles, value-neutral repeats).
    """
    for run in _DIGIT_RUN.finditer(text):
        if run.end() <= start or run.start() >= end:
            continue
        digits = run.group(0)
        if len(digits) >= 6 and any(
            1900 <= int(digits[index : index + 4]) <= 2100 for index in range(len(digits) - 3)
        ):
            return digits, "embedded_digit_sequence", run.start(), run.end()
        if len(digits) != 4 or not 1900 <= int(digits) <= 2100:
            continue
        after = text[run.end() : run.end() + 24]
        followed_by_segment = re.match(r"\s*/\s*\d{3,}(?!\d)", after) is not None
        preceded_by_segment = (
            re.search(r"\d{3,}\s*/\s*$", text[max(0, run.start() - 24) : run.start()]) is not None
        )
        # Walk back over spaces (``… /2026``, ``files / 2026``) to the
        # slash, then over spaces again to the preceding segment: its
        # length is the path-segment test, spaces notwithstanding. Segment
        # chars are letters/marks/digits: ``str.isalnum`` alone stops at
        # combining marks, so a Devanagari segment (``चिवि0`` in doc214's
        # ``पत्रांक :20816परीक्षा/…/2026``) measured 1 char and evaded the
        # walk; Unicode category ``M*`` (Mn/Mc/Me) keeps it whole.
        preceded_by_path = False
        cursor = run.start()
        while cursor > 0 and text[cursor - 1].isspace():
            cursor -= 1
        if cursor > 0 and text[cursor - 1] == "/":
            segment_start = cursor - 1
            while segment_start > 0 and text[segment_start - 1].isspace():
                segment_start -= 1
            segment_end = segment_start
            while segment_start > 0 and (
                text[segment_start - 1].isalnum()
                or text[segment_start - 1] in "_-"
                or unicodedata.category(text[segment_start - 1]).startswith("M")
            ):
                segment_start -= 1
            preceded_by_path = segment_end - segment_start >= 3
        neighbourhood = _span_neighbourhood(text, start, end, CYCLE_YEAR_NEIGHBOURHOOD_CHARS)
        has_cycle_wording = _CYCLE_WORDING.search(neighbourhood) is not None
        if followed_by_segment or preceded_by_segment or preceded_by_path:
            if not has_cycle_wording:
                return digits, "file_reference", run.start(), run.end()
            continue
        # Batch-row bare year (2527/2533): not a range form, no cycle
        # wording, but batch-list wording owns the neighbourhood — a row
        # label year is not cycle evidence. Range forms (``2025-27`` /
        # ``2025/27``) state a cycle and never fire here.
        is_range_form = (
            re.match(r"\s*(?:-|/)\s*\d{2}(?!\d)", text[run.end() : run.end() + 12]) is not None
        )
        if (
            not is_range_form
            and not has_cycle_wording
            and _BATCH_WORDING.search(neighbourhood) is not None
        ):
            return digits, "bare_year_no_cycle_wording", run.start(), run.end()
    return None


_CYCLE_YEAR_TOKEN = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")
_CYCLE_RANGE_TAIL = re.compile(r"\s*(?:-|/)\s*(?:\d{2}|\d{4})(?!\d)")


def _cycle_year_typed_value(value: str) -> int | None:
    """The int year a single-year cycle span states, or ``None``.

    Derivation v15 (2666 shape): the value-neutral text derivation returned
    the raw printed phrase (``वर्ष-2025``) while sibling cycle claims carry
    the bare year — one predicate, two types. A span printing exactly one
    distinct 4-digit year and no range tail (``2026-27`` / ``2026/27``)
    derives that year as an int, whatever wording wraps it (``वर्ष-2025``,
    ``XYZ Entrance Test 2027``, bare ``2026``); the claim span stays the
    full printed phrase, so provenance is unchanged. A range form, several
    distinct years, or no year keeps the printed string exactly as today.
    Consumers already read the value through ``str(...)`` first
    (``exam_windows._year_of``, filters ``_cycle_of``), so int aligns
    without forking them.
    """
    years = {match.group(0) for match in _CYCLE_YEAR_TOKEN.finditer(value)}
    if len(years) != 1:
        return None
    for match in _CYCLE_YEAR_TOKEN.finditer(value):
        if _CYCLE_RANGE_TAIL.match(value[match.end() :]) is not None:
            return None
    return int(next(iter(years)))


_PERIOD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Devanagari words are printed period words, not a guess: वर्ष = year,
    # मासिक/माह = monthly, सेमेस्टर = semester (Hindi fee/salary pages).
    (
        "per_month",
        re.compile(r"per\s*month|monthly|\bp\.?\s*m\.?\b|/\s*month\b|मासिक|माह", re.I),
    ),
    (
        "per_semester",
        re.compile(r"per\s*semester|semester|/\s*sem\b|सेमेस्टर", re.I),
    ),
    (
        # ``\b`` around the abbreviation: "PA" is per annum, but the "PA" inside
        # "LPA" (lakhs per annum) or "Package" is not a period word.
        "per_year",
        re.compile(
            r"per\s*annum|per\s*year|annually|annual|\bp\.?\s*a\.?\b|/\s*year\b|\ba\s+year\b"
            r"|first[-\s]?year|वर्ष",
            re.I,
        ),
    ),
    ("one_time", re.compile(r"one[-\s]?time|registration\s+fee|application\s+fee", re.I)),
)

#: ``fee.period`` narrows to this vocabulary; each word maps to a claim period.
_DOCUMENT_PERIOD_WORDS = {
    "year": "per_year",
    "semester": "per_semester",
    "month": "per_month",
}

_DATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("%Y-%m-%d", re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")),
    # OCR/print spacing around the slashes ("30 / 09/2026") is the same
    # printed date (derivation v13); the token is normalised for strptime
    # only, the verbatim printed form stays the claim's date_text.
    ("%d/%m/%Y", re.compile(r"\b(\d{1,2}\s*/\s*\d{1,2}\s*/\s*\d{4})\b")),
    ("%d-%m-%Y", re.compile(r"\b(\d{1,2}-\d{1,2}-\d{4})\b")),
    ("%d.%m.%Y", re.compile(r"\b(\d{1,2}\.\d{1,2}\.\d{4})\b")),
    ("%d %B %Y", re.compile(r"\b(\d{1,2}\s+[A-Za-z]+\s+\d{4})\b")),
    ("%d %b %Y", re.compile(r"\b(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b")),
)

#: Indian printed deadlines are Asia/Kolkata. A printed time of day is part of
#: the deadline: "up to 5:00 pm on 12/03/2027" is 2027-03-12T11:30Z, still the
#: 12th in both IST and UTC. Only a full-date span reaches the time parser.
_IST = timezone(timedelta(hours=5, minutes=30), "Asia/Kolkata")
_TIME_OF_DAY = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\.?", re.I)
_TIME_OF_DAY_24H = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?!\s*[ap]\.?\s*m\.?)", re.I)

_MONTH_NUMBERS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_MONTH_YEAR = re.compile(r"\b([A-Za-z]{3,9})\.?,?\s+(20\d{2})\b(?!\s*[–-]\s*\d)")
_NUMERIC_MONTH_YEAR = re.compile(r"\b(1[0-2]|0?[1-9])\s*/\s*(20\d{2})\b")

#: Hindi month names as notifications print them ("22 अप्रैल 2027"): the
#: shared date parser reads them for every date predicate (derivation v13,
#: so a Hindi sitting/registration sentence derives its date instead of
#: refusing or passing through as prose). Both ़/़ spellings included.
_HINDI_MONTHS = {
    "जनवरी": 1,
    "फ़रवरी": 2,
    "फरवरी": 2,
    "मार्च": 3,
    "अप्रैल": 4,
    "मई": 5,
    "जून": 6,
    "जुलाई": 7,
    "अगस्त": 8,
    "सितम्बर": 9,
    "सितंबर": 9,
    "अक्टूबर": 10,
    "नवम्बर": 11,
    "नवंबर": 11,
    "दिसम्बर": 12,
    "दिसंबर": 12,
}
_HINDI_MONTH_ALT = "|".join(_HINDI_MONTHS)
_HINDI_DATE = re.compile(rf"\b(\d{{1,2}})\s+({_HINDI_MONTH_ALT})\s+(\d{{4}})\b")
_HINDI_MONTH_YEAR = re.compile(rf"\b({_HINDI_MONTH_ALT})\.?\s+(20\d{{2}})\b")


def _hindi_date_iso(match: re.Match[str]) -> str | None:
    try:
        return date(
            int(match.group(3)), _HINDI_MONTHS[match.group(2)], int(match.group(1))
        ).isoformat()
    except (KeyError, ValueError):
        return None


def _map_replace(
    text: str,
    mapping: list[tuple[int, int]],
    pattern: re.Pattern[str],
    replacement: str,
) -> tuple[str, list[tuple[int, int]]]:
    out: list[str] = []
    out_map: list[tuple[int, int]] = []
    cursor = 0
    for match in pattern.finditer(text):
        for index in range(cursor, match.start()):
            out.append(text[index])
            out_map.append(mapping[index])
        for char in replacement:
            out.append(char)
            out_map.append((match.start(), match.end()))
        cursor = match.end()
    for index in range(cursor, len(text)):
        out.append(text[index])
        out_map.append(mapping[index])
    return "".join(out), out_map


def _transform_chars(
    text: str,
    mapping: list[tuple[int, int]],
    transform: Any,
) -> tuple[str, list[tuple[int, int]]]:
    out: list[str] = []
    out_map: list[tuple[int, int]] = []
    for index, char in enumerate(text):
        for produced in transform(char):
            out.append(produced)
            out_map.append(mapping[index])
    return "".join(out), out_map


def _char_variants(char: str) -> str:
    if char in {"\u2018", "\u2019", "\u201a", "\u201b", "\u201c", "\u201d", "\u201e"}:
        return char.translate(_QUOTE_TABLE)
    if char in {
        "\u2010",
        "\u2011",
        "\u2012",
        "\u2013",
        "\u2014",
        "\u2015",
        "\u2212",
        "\u2045",
        "\u2046",
        "\u2329",
        "\u232a",
        "\u00a0",
        "\u202f",
    }:
        return char.translate(_QUOTE_TABLE)
    if char == "\u00bc":
        # Legacy-font Hindi (Kruti Dev / Chanakya) prints "(" as ¼ and ")" as
        # ½. NFKC would expand them to "1⁄4"/"1⁄2", which can never match the
        # model's ASCII parentheses; mapping to the bracket keeps the span
        # anchored to the original glyph (the claim quote stays verbatim).
        return "("
    if char == "\u00bd":
        return ")"
    return unicodedata.normalize("NFKC", char)


def _expand_digits(variants: str) -> str:
    out: list[str] = []
    for char in variants:
        if char.isascii():
            out.append(char)
            continue
        try:
            digit = unicodedata.digit(char)
        except (TypeError, ValueError):
            out.append(char)
            continue
        out.append(str(digit))
    return "".join(out)


def _currency_code(token: str) -> str:
    if token in _CURRENCY_NAMES:
        return _CURRENCY_NAMES[token]
    lowered = token.lower().rstrip(".")
    # The glued danda/OCR-artifact 0 ("रू0") is consumed with the token but
    # is not part of the currency word.
    if lowered.endswith("0"):
        lowered = lowered[:-1]
    if lowered in {"rs", "inr", "rupee", "rupees", "रूपये", "रुपये", "रूपया", "रुपया", "रु", "रू"}:
        return "INR"
    return token.upper()


def _map_currency(text: str, mapping: list[tuple[int, int]]) -> tuple[str, list[tuple[int, int]]]:
    out: list[str] = []
    out_map: list[tuple[int, int]] = []
    cursor = 0
    for match in _CURRENCY_TOKEN.finditer(text):
        for index in range(cursor, match.start()):
            out.append(text[index])
            out_map.append(mapping[index])
        code = _currency_code(match.group(0))
        if match.start() > 0 and text[match.start() - 1].isalnum():
            # A token glued to the previous word ("शुल्करू0 500") must not
            # canonicalise to "शुल्कINR 500": the glued code has no word
            # boundary and every downstream currency search misses it.
            # The canonical form separates it, exactly as a spaced token
            # would read.
            code = " " + code
        if match.end() < len(text) and (text[match.end()].isdigit() or text[match.end()].isalpha()):
            # ``₹85`` and ``INR850`` both canonicalise to ``INR 850``; a
            # letter glued after the token separates the same way.
            code = code + " "
        for char in code:
            out.append(char)
            out_map.append((match.start(), match.end()))
        cursor = match.end()
    for index in range(cursor, len(text)):
        out.append(text[index])
        out_map.append(mapping[index])
    return "".join(out), out_map


def canonicalise(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Return ``(canonical_text, map)`` where ``map[i]`` is the source span.

    The map keeps every canonical character anchored to the original document,
    so a match on canonical text can be reported as exact document offsets. It
    is deliberately lossless for offsets: expanded tokens (``₹`` -> ``INR``) map
    every produced character back to the whole source token.
    """
    identity = [(index, index + 1) for index in range(len(text))]
    value, mapping = _map_currency(text, identity)
    value, mapping = _transform_chars(value, mapping, _char_variants)
    value, mapping = _transform_chars(value, mapping, _expand_digits)
    value, mapping = _map_replace(value, mapping, _INVISIBLE, "")
    value, mapping = _map_replace(value, mapping, _GROUPING_COMMA, "")
    value, mapping = _map_replace(value, mapping, _WHITESPACE, " ")
    start = len(value) - len(value.lstrip(" "))
    end = len(value.rstrip(" "))
    if end <= start:
        return "", []
    return value[start:end], mapping[start:end]


# --------------------------------------------------------------------------- span resolution


@dataclass(frozen=True)
class SpanMatch:
    start: int
    end: int
    quote: str
    mode: Literal["exact", "normalised", "repaired", "fuzzy"]
    ratio: float

    @property
    def penalty(self) -> float:
        return 1.0 if self.mode == "exact" else REWRITE_CONFIDENCE_PENALTY


@dataclass(frozen=True)
class RowIdentity:
    """Which table row a resolved value belongs to (provenance, not a guess)."""

    table_index: int
    table_page: int | None
    row_index: int
    row_label: str | None
    column_header: str | None
    value_cell: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "table_index": self.table_index,
            "table_page": self.table_page,
            "row_index": self.row_index,
            "row_label": self.row_label,
            "column_header": self.column_header,
            "value_cell": self.value_cell,
        }


@dataclass(frozen=True)
class SpanResolution:
    status: Literal["resolved", "ambiguous", "unresolved"]
    match: SpanMatch | None = None
    detail: str = ""
    disambiguation: Disambiguation = "none"
    #: Which ladder rung resolved the span (``None`` while unresolved).
    scope: ResolutionScope | None = None
    #: 1-based page the resolved span sits on, when page geometry was supplied.
    page_no: int | None = None
    #: The scope instance's span (the page or the section, absolute offsets).
    scope_span: tuple[int, int] | None = None
    #: The printed heading text, for ``scope == "section"``.
    scope_label: str | None = None
    #: Root→leaf breadcrumb of heading titles for ``scope == "section"`` (W8
    #: outline bounds only; ``None`` for the flat W7 heuristic bounds).
    scope_path: tuple[str, ...] | None = None
    context_quote: str | None = None
    context_span: tuple[int, int] | None = None
    row: RowIdentity | None = None
    row_span: tuple[int, int] | None = None
    #: The table header row's span (verify-phase1 Fix 3): stamped onto the
    #: claim qualifier so the verifier's seed window can widen to cover
    #: the header a row value belongs to, however interleaved the print.
    header_span: tuple[int, int] | None = None
    column_uncertain: bool = False
    #: A supplied context matched nothing in the document; the ladder treated
    #: it as absent and continued (recorded on the claim qualifier).
    context_unmatched: bool = False
    #: The criterion that picked the window-rung pair: ``same_line`` |
    #: ``nearest`` | ``sentence`` (recorded as ``window_tie_break``).
    tie_break: str | None = None

    @property
    def repaired(self) -> bool:
        return self.match is not None and self.match.mode in {"repaired", "fuzzy"}


#: Same-line or +/- this many characters: the fallback block for a quote whose
#: context is not a table cell. Deliberately small: a row is local, a page is not.
CONTEXT_WINDOW_CHARS = 200

#: The model often copies several table labels into ``context`` at once
#: ("Tuition Fee / English / SEMESTER I"). Each part is matched separately.
_CONTEXT_SPLIT = re.compile(r"[/,|]")

#: A line repeated verbatim on at least this fraction of the document's pages
#: is a running header/footer, not evidence. Verbatim only: two fee lines that
#: differ by an amount are distinct evidence, never boilerplate.
BOILERPLATE_PAGE_FRACTION = 0.5
BOILERPLATE_MIN_PAGES = 3

_NUMERIC_CELL = re.compile(
    r"^(?:(?:INR|USD|GBP|EUR|AUD|CAD|AED|SGD|JPY|CHF)\s*)?\d[\d,]*(?:\.\d+)?\s*%?$"
)


def _ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    import difflib

    return difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()


#: Similarity floor for the fuzzy quote rung (brief §9 / doc 10): a quote that
#: occurs neither exactly nor canonically may still resolve to the document's
#: own near-identical substring. The published span is always that matched
#: substring — never the model's near-miss string — so spans stay exact.
FUZZY_THRESHOLD = 0.95


def _match_fuzzy(text: str, quote: str, threshold: float) -> SpanResolution:
    """Resolve ``quote`` to its unique near-identical document substring.

    Deterministic and bounded: the longest-match anchor fixes the start
    neighbourhood, widths vary only within the edit budget the threshold
    allows, and a truncated-prefix window (which scores deceptively high by
    matching only the quote's beginning) never counts. Two starts tying at
    the best ratio — or the winning window occurring more than once — stay
    ``ambiguous``; nothing at or above ``threshold`` stays ``unresolved``.
    """
    import difflib

    if not quote or len(quote) > len(text):
        return SpanResolution("unresolved", detail="quote does not occur in the text")
    matcher = difflib.SequenceMatcher(None, quote, text, autojunk=False)
    longest = matcher.find_longest_match(0, len(quote), 0, len(text))
    if longest.size == 0:
        return SpanResolution("unresolved", detail="quote does not occur in the text")
    anchor = max(0, longest.b - longest.a)
    max_delta = max(1, int(len(quote) * (1.0 - threshold)) + 1)
    best_by_start: dict[int, tuple[float, str]] = {}
    for start in range(anchor - 2, anchor + 3):
        if start < 0:
            continue
        for width_delta in range(-max_delta, max_delta + 1):
            width = len(quote) + width_delta
            if width <= 0 or start + width > len(text):
                continue
            window = text[start : start + width]
            if width < len(quote) and quote.startswith(window):
                continue  # a truncated prefix is not a match
            ratio = _ratio(quote, window)
            if start not in best_by_start or ratio > best_by_start[start][0]:
                best_by_start[start] = (ratio, window)
    if not best_by_start:
        return SpanResolution("unresolved", detail="quote does not occur in the text")
    best_ratio = max(ratio for ratio, _window in best_by_start.values())
    if best_ratio < threshold:
        return SpanResolution(
            "unresolved",
            detail=(
                f"quote does not occur in the text and its best fuzzy ratio "
                f"{best_ratio:.2f} is below {threshold:.2f}"
            ),
        )
    winners = [start for start, (ratio, _w) in best_by_start.items() if ratio == best_ratio]
    if len(winners) != 1:
        return SpanResolution(
            "ambiguous", detail="quote fuzzily matches more than one window in the text"
        )
    start = winners[0]
    window = best_by_start[start][1]
    if len(_occurrences(text, window)) != 1:
        return SpanResolution(
            "ambiguous", detail="quote fuzzily matches a window that occurs more than once"
        )
    return SpanResolution(
        "resolved",
        SpanMatch(start, start + len(window), window, "fuzzy", best_ratio),
    )


def _unique(haystack: str, needle: str) -> tuple[int, int] | Literal["ambiguous"] | None:
    first = haystack.find(needle)
    if first == -1:
        return None
    if haystack.find(needle, first + 1) != -1:
        return "ambiguous"
    return first, first + len(needle)


def _match_exact(text: str, quote: str) -> SpanResolution:
    found = _unique(text, quote)
    if found == "ambiguous":
        return SpanResolution("ambiguous", detail="quote occurs more than once in the text")
    if found is None:
        return SpanResolution("unresolved", detail="quote does not occur in the text")
    start, end = found
    return SpanResolution("resolved", SpanMatch(start, end, text[start:end], "exact", 1.0))


def _match_canonical(text: str, quote: str) -> SpanResolution:
    canonical_text, mapping = canonicalise(text)
    canonical_quote, _ = canonicalise(quote)
    if not canonical_quote or not canonical_text:
        return SpanResolution("unresolved", detail="quote is empty after canonicalisation")
    found = _unique(canonical_text, canonical_quote)
    if found == "ambiguous":
        return SpanResolution(
            "ambiguous", detail="quote matches more than one normalised occurrence"
        )
    if found is None:
        # Whitespace-deleted rung: conversion sometimes drops or joins lines
        # at word boundaries ("1UniversityRegistration2500" for "University
        # Registration 2500", "period \noffour years…fromthe" for "period of
        # four years…"), so the canonical single-spaced forms differ only in
        # whitespace. Compare with ALL whitespace deleted and anchor the hit
        # through the same offset map; a similarity guard on the canonical
        # forms refuses a match that is more than whitespace-different.
        return _match_whitespace_deleted(text, canonical_text, mapping, canonical_quote)
    start, end = found
    original_start = mapping[start][0]
    original_end = mapping[end - 1][1]
    matched = text[original_start:original_end]
    return SpanResolution(
        "resolved",
        SpanMatch(original_start, original_end, matched, "normalised", _ratio(quote, matched)),
    )


#: Canonical-ratio floor for the whitespace-deleted rung: the matched span's
#: canonical form may differ from the canonical quote only by whitespace that
#: conversion dropped or joined, never by different words.
_WHITESPACE_RUNG_MIN_RATIO = 0.9


def _match_whitespace_deleted(
    text: str,
    canonical_text: str,
    mapping: list[tuple[int, int]],
    canonical_quote: str,
) -> SpanResolution:
    """Resolve ``canonical_quote`` ignoring whitespace entirely.

    Both sides are compared with every space deleted; the single occurrence
    (if) maps back through ``mapping`` to exact source offsets. Zero
    occurrences stay unresolved, several stay ambiguous, and a canonical
    ratio below the guard refuses the match outright — unrelated text whose
    whitespace-deleted form merely embeds the quote inside longer words is
    still caught by the ratio guard, because its canonical form differs by
    more than whitespace.
    """
    deleted_quote = canonical_quote.replace(" ", "")
    if not deleted_quote:
        return SpanResolution("unresolved", detail="quote is empty after canonicalisation")
    deleted_index: list[int] = []
    deleted_chars: list[str] = []
    for index, char in enumerate(canonical_text):
        if char != " ":
            deleted_chars.append(char)
            deleted_index.append(index)
    deleted_text = "".join(deleted_chars)
    hits: list[int] = []
    start = deleted_text.find(deleted_quote)
    while start != -1:
        hits.append(start)
        start = deleted_text.find(deleted_quote, start + 1)
    if not hits:
        return SpanResolution("unresolved", detail="quote does not occur after normalisation")
    if len(hits) > 1:
        return SpanResolution(
            "ambiguous", detail="quote matches more than one normalised occurrence"
        )
    first = hits[0]
    span_start = deleted_index[first]
    span_end = deleted_index[first + len(deleted_quote) - 1]
    original_start = mapping[span_start][0]
    original_end = mapping[span_end][1]
    matched = text[original_start:original_end]
    canonical_matched, _ = canonicalise(matched)
    ratio = _ratio(canonical_quote, canonical_matched)
    if ratio < _WHITESPACE_RUNG_MIN_RATIO:
        return SpanResolution(
            "unresolved",
            detail=(
                "quote matches only with whitespace deleted and its canonical "
                f"ratio {ratio:.2f} is below {_WHITESPACE_RUNG_MIN_RATIO}; refusing it"
            ),
        )
    return SpanResolution(
        "resolved",
        SpanMatch(original_start, original_end, matched, "normalised", ratio),
    )


def _repair_candidates(quote: str) -> list[str]:
    """Exactly one deterministic repair pass; no fuzzy window search."""
    candidates: list[str] = []
    stripped = quote.strip(" \t\r\n.,;:()[]{}\"'")
    if stripped and stripped != quote:
        candidates.append(stripped)
    lines = [line.strip() for line in quote.splitlines() if line.strip()]
    if len(lines) > 1:
        candidates.append(max(lines, key=len))
    elif lines and lines[0] != quote:
        candidates.append(lines[0])
    seen: set[str] = set()
    unique: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


#: A printed full date in the shapes Indian notifications use: day with an
#: optional ordinal suffix, a month name, an optional comma, a year; the
#: numeric forms in the printed day/month/year order; ISO.
_PRINTED_DATE = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4}"
    r"|\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}[/.]\d{1,2}[/.]\d{4})\b",
    re.I,
)


def _printed_date(token: str) -> date | None:
    """The day a printed date token denotes, or ``None`` (never a guess).

    Only the spelling is normalised (ordinal suffix dropped, comma removed);
    an impossible day ("31 February") is rejected by ``strptime``.
    """
    text = token.strip()
    ordinal = re.match(r"^(\d{1,2})(?:st|nd|rd|th)\b", text, re.I)
    if ordinal is not None:
        text = f"{ordinal.group(1)}{text[ordinal.end() :]}"
    text = re.sub(r"\s+", " ", text.replace(",", " ")).strip()
    for fmt in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d", "%d/%m/%Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _printed_month(token: str) -> tuple[int, int] | None:
    """The ``(year, month)`` a printed month token denotes, or ``None``."""
    match = _MONTH_YEAR.search(token)
    if match is not None:
        month = _MONTH_NUMBERS.get(match.group(1)[:3].lower())
        if month is not None:
            return int(match.group(2)), month
    match = _NUMERIC_MONTH_YEAR.search(token)
    if match is not None:
        return int(match.group(2)), int(match.group(1))
    return None


def _date_repair_candidates(text: str, quote: str) -> list[str]:
    """The document's own spelling of the date the quote names, when it differs.

    A date field's evidence is the printed date itself. A quote that joins
    fragments of interleaved table cells cannot occur verbatim, but the date it
    names does; this returns those printed tokens verbatim from ``text`` (never
    a normalised or completed form). The equivalence is by parsed day (or
    month), so "18th December, 2026" and "18 December 2026" match while a
    different date never does. Candidates keep text order.
    """
    wanted = next(
        (parsed for token in _PRINTED_DATE.findall(quote) if (parsed := _printed_date(token))),
        None,
    )
    if wanted is not None:
        return list(
            dict.fromkeys(
                match.group(0)
                for match in _PRINTED_DATE.finditer(text)
                if _printed_date(match.group(0)) == wanted
            )
        )
    month = next(
        (
            parsed
            for match in _MONTH_YEAR.finditer(quote)
            if (parsed := _printed_month(match.group(0)))
        ),
        None,
    )
    if month is None:
        return []
    return list(
        dict.fromkeys(
            match.group(0)
            for match in _MONTH_YEAR.finditer(text)
            if _printed_month(match.group(0)) == month
        )
    )


# --------------------------------------------------------------------------- context
# A table row is only meaningful with its row header. The model supplies
# ``context``; this block turns it into a location, never a guess.
#
# Tables arrive from acquisition as duck-typed objects (or mappings) with
# ``rows``, ``page``, ``cells`` and ``column_header_uncertain`` so extraction
# stays independent of the acquisition package's concrete classes.


def _attr(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def _cell_norm(value: Any) -> str:
    text, _ = canonicalise(str(value or ""))
    return text.strip()


def _rows_of(table: Any) -> list[list[str]]:
    rows = _attr(table, "rows", None) or []
    return [[str(cell) for cell in row] for row in rows]


def _is_numeric_cell(value: str | None) -> bool:
    return bool(value and _NUMERIC_CELL.match(_cell_norm(value)))


def _occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    """Every occurrence, exact first, then canonical (mapped to source offsets)."""
    if not needle:
        return []
    exact: list[tuple[int, int]] = []
    start = text.find(needle)
    while start != -1:
        exact.append((start, start + len(needle)))
        start = text.find(needle, start + 1)
    if exact:
        return exact
    canonical_text, mapping = canonicalise(text)
    canonical_needle, _ = canonicalise(needle)
    if not canonical_needle or not canonical_text:
        return []
    hits: list[tuple[int, int]] = []
    start = canonical_text.find(canonical_needle)
    while start != -1 and start + len(canonical_needle) <= len(mapping):
        span = (mapping[start][0], mapping[start + len(canonical_needle) - 1][1])
        if span not in hits:
            hits.append(span)
        start = canonical_text.find(canonical_needle, start + 1)
    return hits


def quote_occurrence_count(text: str, quote: str) -> int:
    """How many times ``quote`` occurs in ``text`` (exact, else normalised).

    The chunked path validates against one window slice but must label a
    quote honestly: absent from its window yet occurring several times in the
    full text is an ambiguous span, not an unresolved one. This count is the
    full-text evidence for that label.
    """
    return len(_quote_occurrences(text, quote or ""))


def _quote_occurrences(text: str, quote: str) -> list[tuple[int, int, str]]:
    """Quote hits as ``(start, end, mode)``: exact hits, else normalised hits."""
    hits: list[tuple[int, int, str]] = []
    start = text.find(quote)
    while start != -1:
        hits.append((start, start + len(quote), "exact"))
        start = text.find(quote, start + 1)
    if hits:
        return hits
    for start, end in _occurrences(text, quote):
        hits.append((start, end, "normalised"))
    return hits


@dataclass(frozen=True)
class _TableBlock:
    table_index: int
    page: int | None
    context_text: str
    start: int
    end: int
    rows: list[list[str]]
    first_row: int
    last_row: int
    anchor_col: int
    column_header_uncertain: bool


def _next_anchor_text(tables: list[Any], table_index: int, last_row: int, col: int) -> str | None:
    """The cell that closes this block: next row's anchor, else the next table."""
    rows = _rows_of(tables[table_index])
    if last_row < len(rows) and col < len(rows[last_row]) and _cell_norm(rows[last_row][col]):
        return rows[last_row][col]
    for index in range(table_index + 1, len(tables)):
        for row in _rows_of(tables[index]):
            for cell in row:
                if _cell_norm(cell):
                    return cell
    return None


def _context_parts(context: str) -> list[str]:
    """Split a composite context into normalised, de-duplicated parts."""
    parts: list[str] = []
    for chunk in _CONTEXT_SPLIT.split(context):
        part = _cell_norm(chunk)
        if part and part not in parts:
            parts.append(part)
    return parts


def _context_matches(text: str, context: str, tables: list[Any] | None) -> bool:
    """Whether a supplied context names anything in the document.

    A context that matches nothing cannot point anywhere, so the ladder may
    treat it as absent. Any match - the whole context in the text, or one part
    equal to a table cell - makes it a real (and possibly failed) location that
    must never be widened past.
    """
    if _occurrences(text, context):
        return True
    parts = _context_parts(context)
    if not tables or not parts:
        return False
    return bool(_anchors_for(tables, set(parts)))


def _anchors_for(tables: list[Any], wanted: set[str]) -> list[tuple[int, int, int]]:
    anchors: list[tuple[int, int, int]] = []
    for table_index, table in enumerate(tables):
        for row_index, row in enumerate(_rows_of(table)):
            for col_index, cell in enumerate(row):
                if _cell_norm(cell) in wanted:
                    anchors.append((table_index, row_index, col_index))
    return anchors


def _header_rows(table: Any) -> set[int]:
    """Rows acquisition marked as column headers (row 0 when it said nothing)."""
    rows: set[int] = set()
    for link in _attr(table, "cells", None) or ():
        header_row = _attr(link, "header_row", None)
        if isinstance(header_row, int):
            rows.add(header_row)
    if not rows and _rows_of(table):
        rows.add(0)
    return rows


def _block_from_anchor(
    text: str, tables: list[Any], table_index: int, row_index: int, col_index: int
) -> _TableBlock | None:
    rows = _rows_of(tables[table_index])
    last_row = len(rows)
    if row_index not in _header_rows(tables[table_index]):
        for candidate in range(row_index + 1, len(rows)):
            row = rows[candidate]
            if col_index < len(row) and _cell_norm(row[col_index]):
                last_row = candidate
                break
    context_text = rows[row_index][col_index]
    context_hits = _occurrences(text, context_text)
    if len(context_hits) != 1:
        return None
    start = context_hits[0][0]
    end = len(text)
    anchor = _next_anchor_text(tables, table_index, last_row, col_index)
    if anchor:
        boundary = text.find(anchor, start)
        if boundary == -1:
            boundary = text.find(_cell_norm(anchor), start)
        if boundary > start:
            end = boundary
    if end <= start:
        return None
    return _TableBlock(
        table_index=table_index,
        page=_attr(tables[table_index], "page", None),
        context_text=context_text,
        start=start,
        end=end,
        rows=rows,
        first_row=row_index,
        last_row=last_row,
        anchor_col=col_index,
        column_header_uncertain=bool(_attr(tables[table_index], "column_header_uncertain", False)),
    )


def _block_part_score(block: _TableBlock, parts: list[str]) -> int:
    """How many context parts the block prints (its rows plus its header row)."""
    cells: set[str] = set()
    for row in block.rows[block.first_row : block.last_row]:
        cells.update(_cell_norm(cell) for cell in row if _cell_norm(cell))
    if block.rows:
        cells.update(_cell_norm(cell) for cell in block.rows[0] if _cell_norm(cell))
    return sum(1 for part in parts if part in cells)


def _table_block(text: str, context: str, tables: list[Any]) -> _TableBlock | None:
    """Locate the table block this context names.

    The whole context is tried as one anchor cell first (the W7 contract).
    When it is not a cell, a composite context is split on ``/``, ``,`` and
    ``|`` and every part is matched against anchor cells and column headers:
    the block whose rows print the most parts wins, and only when that block
    is unique. A context that matches nothing returns ``None``; the caller
    decides whether that means "absent" or "contradiction".

    A block starts at the row that prints the header cell (institute, group,
    scheme) and runs until the same column is filled again. A header-row
    anchor names a column for the whole table, so its block is the table.
    """
    context_norm = _cell_norm(context)
    if not context_norm:
        return None
    anchors = _anchors_for(tables, {context_norm})
    if len(anchors) == 1:
        return _block_from_anchor(text, tables, *anchors[0])
    if anchors:
        return None
    parts = _context_parts(context)
    if len(parts) < 2:
        return None
    candidates: dict[tuple[int, int], tuple[int, _TableBlock]] = {}
    part_anchors = _anchors_for(tables, set(parts))
    row_anchors = [
        anchor for anchor in part_anchors if anchor[1] not in _header_rows(tables[anchor[0]])
    ]
    # A data cell names a row group; a header names a whole column and is only
    # used when no data cell matched (otherwise the header's table-wide block
    # would tie with the precise row block).
    for anchor in row_anchors or part_anchors:
        block = _block_from_anchor(text, tables, *anchor)
        if block is None:
            continue
        score = _block_part_score(block, parts)
        key = (block.table_index, block.first_row)
        if key not in candidates or score > candidates[key][0]:
            candidates[key] = (score, block)
    if not candidates:
        return None
    best = max(score for score, _block in candidates.values())
    winners = [block for score, block in candidates.values() if score == best]
    return winners[0] if len(winners) == 1 else None


def _header_cell_for(
    tables: list[Any], table_index: int, row_index: int, value_cell: str | None
) -> str | None:
    """The header row's text for the column of ``value_cell`` (geometry fallback).

    Acquisition's per-cell links are the precise header association; when a
    table carries none (or the value cell is not linked), the column index of
    the value cell in its own row is matched against the header rows. This is
    table geometry, not a guess: the cell sits in a column, and the header row
    labels that column.
    """
    rows = _rows_of(tables[table_index])
    if row_index >= len(rows) or not value_cell:
        return None
    wanted = _cell_norm(value_cell)
    row = rows[row_index]
    column = next((index for index, cell in enumerate(row) if _cell_norm(cell) == wanted), None)
    if column is None:
        return None
    headers = [
        rows[header][column].strip()
        for header in sorted(_header_rows(tables[table_index]))
        if header < len(rows) and column < len(rows[header]) and _cell_norm(rows[header][column])
    ]
    return " ".join(headers) if headers else None


def _column_header_for(
    tables: list[Any], table_index: int, row_index: int, value_cell: str | None
) -> tuple[str | None, bool]:
    """Header text and uncertainty for the row's numeric cell.

    ``column_header_uncertain`` is acquisition's merged-cell safety flag. When
    per-cell links exist they decide cell by cell; only when a table carries no
    links does the table-wide flag apply. A cell that is not linked falls back
    to the header row cell of its own column (geometry), never to a guess.
    """
    table = tables[table_index]
    links = _attr(table, "cells", None) or ()
    if not links:
        return _header_cell_for(tables, table_index, row_index, value_cell), bool(
            _attr(table, "column_header_uncertain", False)
        )
    wanted = _cell_norm(value_cell)
    row_links = [
        link
        for link in links
        if int(_attr(link, "row", -1)) == row_index
        and _is_numeric_cell(str(_attr(link, "text", "") or ""))
        and (not wanted or _cell_norm(_attr(link, "text", "")) == wanted)
    ]
    if not row_links:
        return _header_cell_for(tables, table_index, row_index, value_cell), False
    link = row_links[-1]
    return (
        _attr(link, "header_text", None),
        bool(_attr(link, "ambiguous", False)),
    )


def _value_cell_for(row: list[str], quote: str) -> str | None:
    """The row's numeric cell the quote points at (the last token wins).

    A quote is often a label plus a cell ("Hostel Fee 8500.00"): the cell that
    matches the quote's last token is the value, never the row's serial number.
    Without a token match the row's last numeric cell is the value.
    """
    tokens = _cell_norm(quote).split()
    last_token = tokens[-1] if tokens else ""
    numerics = [cell.strip() for cell in row if _is_numeric_cell(cell)]
    return next(
        (cell for cell in reversed(numerics) if _cell_norm(cell) == last_token),
        numerics[-1] if numerics else None,
    )


def _header_span_for(
    text: str, tables: list[Any], table_index: int, row_index: int
) -> tuple[int, int] | None:
    """The header row's span in ``text`` for one table row, or ``None``.

    The nearest header row above ``row_index`` (acquisition's marked
    header rows), located through the same sequential cell walk as row
    spans. Verify-phase1 Fix 3: the verifier widens its seed window to
    this span so an interleaved table's label↔value association (the
    2812/2836/1857/1909 false-reject shapes) is judged row-wise.
    """
    if not (0 <= table_index < len(tables)):
        return None
    headers = [row for row in _header_rows(tables[table_index]) if row < row_index]
    if not headers:
        return None
    header_row = max(headers)
    for table, index, start, end in _row_spans(text, tables):
        if (table, index) == (table_index, header_row):
            return (start, end)
    return None


def _identity_for_row(
    text: str,
    tables: list[Any],
    table_index: int,
    row_index: int,
    row: list[str],
    quote: str,
    match_span: tuple[int, int],
    search_from: int,
) -> tuple[RowIdentity, tuple[int, int] | None, bool, tuple[int, int] | None]:
    """Build the row identity (label, value cell, header) for one known row."""
    labels = [cell.strip() for cell in row if cell.strip() and not _is_numeric_cell(cell)]
    row_label = labels[-1] if labels else None
    value_cell = _value_cell_for(row, quote)
    header, uncertain = _column_header_for(tables, table_index, row_index, value_cell)
    row_span: tuple[int, int] | None = None
    if row_label:
        position = text.rfind(row_label, search_from, match_span[1])
        if position != -1:
            row_span = (position, match_span[1])
    identity = RowIdentity(
        table_index=table_index,
        table_page=_attr(tables[table_index], "page", None),
        row_index=row_index,
        row_label=row_label,
        column_header=header,
        value_cell=value_cell,
    )
    return identity, row_span, uncertain, _header_span_for(text, tables, table_index, row_index)


def _row_identity(
    text: str, block: _TableBlock, quote: str, tables: list[Any], match_span: tuple[int, int]
) -> tuple[RowIdentity | None, tuple[int, int] | None, bool, tuple[int, int] | None]:
    """Which row of the block the matched span belongs to, plus its provenance."""
    quote_norm = _cell_norm(quote)
    candidates: list[int] = []
    for row_index in range(block.first_row, block.last_row):
        joined = " ".join(_cell_norm(cell) for cell in block.rows[row_index] if _cell_norm(cell))
        if quote_norm and quote_norm in joined:
            candidates.append(row_index)
    if len(candidates) != 1:
        return None, None, False, None
    row_index = candidates[0]
    identity, row_span, uncertain, header_span = _identity_for_row(
        text,
        tables,
        block.table_index,
        row_index,
        block.rows[row_index],
        quote,
        match_span,
        block.start,
    )
    return identity, row_span, uncertain, header_span


def locate_row(
    text: str, quote: str, tables: list[Any], match_span: tuple[int, int]
) -> tuple[RowIdentity, tuple[int, int] | None, bool, tuple[int, int] | None] | None:
    """Attach row provenance to an already-unique span, if exactly one row holds it.

    Used for numeric fields so the value is parsed from the row's numeric cell
    (never the serial number) and so an uncertain column header still rejects
    the claim. More than one matching row ⇒ no attribution (the span was unique
    by itself; guessing a row would add nothing).
    """
    quote_norm = _cell_norm(quote)
    if not quote_norm:
        return None
    candidates: list[tuple[int, int]] = []
    for table_index, table in enumerate(tables):
        for row_index, row in enumerate(_rows_of(table)):
            joined = " ".join(_cell_norm(cell) for cell in row if _cell_norm(cell))
            if quote_norm in joined:
                candidates.append((table_index, row_index))
    if len(candidates) != 1:
        return None
    table_index, row_index = candidates[0]
    rows = _rows_of(tables[table_index])
    return _identity_for_row(
        text,
        tables,
        table_index,
        row_index,
        rows[row_index],
        quote,
        match_span,
        0,
    )


# --------------------------------------------------------------------------- institution


@dataclass(frozen=True)
class InstitutionIdentity:
    """The institution one table row belongs to, and how the name was found.

    ``source`` is ``context_row`` when the extractor's context anchor named the
    institution the quote was resolved under, ``row_group`` when the name was
    read from the institution column of the row's group (the matrix prints the
    institution once and leaves its continuation rows blank).
    """

    name: str
    source: Literal["context_row", "row_group"]
    span: tuple[int, int] | None = None


#: Generic institution words from the ER lexicon (never a name list).
_INSTITUTION_MARKERS: tuple[str, ...] = tuple(
    phrase.casefold() for phrase in DEFAULT_LEXICON.legal_phrases if phrase.strip()
)


def _looks_like_institution(value: str | None) -> bool:
    text = _cell_norm(value).casefold()
    return bool(text) and any(marker in text for marker in _INSTITUTION_MARKERS)


def _institution_columns(table: Any) -> list[int]:
    """Columns whose header cell names an institution (e.g. "Name of the Institution")."""
    rows = _rows_of(table)
    columns: list[int] = []
    for row_index in sorted(_header_rows(table)):
        if row_index >= len(rows):
            continue
        for col_index, cell in enumerate(rows[row_index]):
            if _looks_like_institution(cell) and col_index not in columns:
                columns.append(col_index)
    return columns


def _table_institution_names(tables: list[Any], table_index: int) -> set[str]:
    """Distinct institutions governing one table's data rows (header rows excluded).

    Each row is attributed to the nearest printed institution above it, so a
    second institution-like column (an affiliated university beside the
    college) does not turn one institution into two.
    """
    rows = _rows_of(tables[table_index])
    headers = _header_rows(tables[table_index])
    names: set[str] = set()
    for row_index in range(len(rows)):
        if row_index in headers:
            continue
        name = _row_group_institution(tables, table_index, row_index)
        if name:
            names.add(name)
    return names


def _document_is_multi_institution(tables: list[Any]) -> bool:
    """True when the document's tables print more than one institution.

    One table may hold every college (the TN matrix) or each page may hold one
    college; both are multi-institution documents, and an unattributed aggregate
    in either cannot be published as the document entity's.
    """
    distinct: list[str] = []
    for table_index in range(len(tables)):
        for name in sorted(_table_institution_names(tables, table_index)):
            if not any(_same_institution(name, seen) for seen in distinct):
                distinct.append(name)
                if len(distinct) > 1:
                    return True
    return False


def _row_group_institution(tables: list[Any], table_index: int, row_index: int) -> str | None:
    """The institution governing ``row_index``: nearest printed cell above it.

    A matrix prints the institution once at the head of its row group and leaves
    the column blank on continuation rows (a ``Total`` row included), so the
    nearest non-empty cell in an institution column is that row's institution.
    Header cells are never institution names. Two columns that disagree leave
    the row unattributed (``None``) instead of guessing.
    """
    rows = _rows_of(tables[table_index])
    headers = _header_rows(tables[table_index])
    best: tuple[int, int, str] | None = None  # (distance, -column, name)
    for col_index in _institution_columns(tables[table_index]):
        for candidate in range(row_index, -1, -1):
            if candidate in headers or candidate >= len(rows):
                continue
            cell = rows[candidate][col_index] if col_index < len(rows[candidate]) else ""
            if not _cell_norm(cell):
                continue
            key = (row_index - candidate, -col_index, cell.strip())
            if best is None or key[:2] < best[:2]:
                best = key
            break
    return best[2] if best is not None else None


def _names_a_header(tables: list[Any], context: str) -> bool:
    wanted = _cell_norm(context)
    if not wanted:
        return False
    for table in tables:
        rows = _rows_of(table)
        for row_index in _header_rows(table):
            if row_index < len(rows) and any(
                _cell_norm(cell) == wanted for cell in rows[row_index]
            ):
                return True
    return False


def _same_institution(left: str, right: str) -> bool:
    first, second = _cell_norm(left).casefold(), _cell_norm(right).casefold()
    if not first or not second:
        return False
    return first == second or first in second or second in first


def _institution_span(text: str, name: str, before: int | None) -> tuple[int, int] | None:
    """The printed occurrence of ``name`` nearest before the value span."""
    hits = _occurrences(text, name)
    if not hits:
        return None
    if before is None:
        return hits[0]
    preceding = [hit for hit in hits if hit[1] <= before]
    return preceding[-1] if preceding else hits[0]


def _institution_identity(
    text: str, tables: list[Any], resolution: SpanResolution
) -> InstitutionIdentity | None:
    """Which institution the resolved row belongs to, if the table says.

    The row wins over the model's context: a context anchor can be a column
    header or a nearby block, but the row the value was resolved in is the
    authority. The context is used only when it names an institution, is not a
    header, and does not contradict the row.
    """
    row = resolution.row
    from_row = (
        _row_group_institution(tables, row.table_index, row.row_index) if row is not None else None
    )
    context = (resolution.context_quote or "").strip()
    if (
        context
        and _looks_like_institution(context)
        and not _names_a_header(tables, context)
        and (from_row is None or _same_institution(context, from_row))
    ):
        return InstitutionIdentity(context, "context_row", resolution.context_span)
    if from_row:
        before = resolution.match.start if resolution.match is not None else None
        return InstitutionIdentity(from_row, "row_group", _institution_span(text, from_row, before))
    return None


def _resolve_in_block(
    text: str, quote: str, block: _TableBlock, tables: list[Any], detail: str
) -> SpanResolution:
    hits = _quote_occurrences(text, quote)
    inside = [hit for hit in hits if block.start <= hit[0] and hit[1] <= block.end]
    if len(inside) != 1:
        if not inside:
            # The quote may be a label+value pair the table prints in separate
            # cells: compose it from exactly one row of this block and publish
            # only the row's verbatim value cell.
            composed = _compose_row_span(
                text,
                quote,
                tables,
                [
                    (block.table_index, row_index)
                    for row_index in range(block.first_row, block.last_row)
                ],
                detail,
            )
            if composed.status == "resolved":
                return replace(
                    composed,
                    context_quote=block.context_text,
                    context_span=(block.start, block.start + len(block.context_text)),
                )
            reason = (
                f"context {block.context_text!r} names a table block that does not "
                f"contain the quote; {composed.detail}"
            )
        else:
            reason = (
                f"{len(inside)} occurrences of the quote fall in the block headed by "
                f"{block.context_text!r}"
            )
        return SpanResolution("ambiguous", detail=f"{detail}; {reason}")
    start, end, mode = inside[0]
    matched = text[start:end]
    identity, row_span, uncertain, header_span = _row_identity(
        text, block, quote, tables, (start, end)
    )
    return SpanResolution(
        "resolved",
        SpanMatch(
            start,
            end,
            matched,
            mode,  # type: ignore[arg-type]
            1.0 if mode == "exact" else _ratio(quote, matched),
        ),
        disambiguation="context_row",
        scope="row",
        context_quote=block.context_text,
        context_span=(block.start, block.start + len(block.context_text)),
        row=identity,
        row_span=row_span,
        header_span=header_span,
        column_uncertain=uncertain,
    )


def _same_line(text: str, start: int, end: int, position: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end == -1:
        line_end = len(text)
    return line_start <= position < line_end


def _distance(first: tuple[int, int], second: tuple[int, int]) -> int:
    """Gap between two spans (0 when they touch or overlap)."""
    if first[1] <= second[0]:
        return second[0] - first[1]
    if second[1] <= first[0]:
        return first[0] - second[1]
    return 0


_SENTENCE_END = re.compile(r"[.!?](?:\s|$)")


def _same_sentence(text: str, first: tuple[int, int], second: tuple[int, int]) -> bool:
    """True when no sentence terminator sits between the two spans."""
    left, right = (first, second) if first[0] <= second[0] else (second, first)
    if left[1] >= right[0]:
        return True
    return _SENTENCE_END.search(text, left[1], right[0]) is None


def _within_window(text: str, hit: tuple[int, int, str], span: tuple[int, int]) -> bool:
    """Is ``span`` on the hit's line or inside its +/- CONTEXT_WINDOW_CHARS window?"""
    return _same_line(text, hit[0], hit[1], span[0]) or (
        hit[0] - CONTEXT_WINDOW_CHARS <= span[0] and span[1] <= hit[1] + CONTEXT_WINDOW_CHARS
    )


def _resolve_in_window(
    text: str,
    quote: str,
    hits: list[tuple[int, int, str]],
    context: str,
    detail: str,
) -> SpanResolution:
    """Bounded-window rung with a deterministic nearest-match tie-break.

    Every (quote occurrence, context occurrence) pair inside the same line or
    the +/- ``CONTEXT_WINDOW_CHARS`` window is ranked by: same line first, then
    smallest distance, then same sentence. The best pair must name exactly one
    quote occurrence; the criterion that decided is recorded as
    ``tie_break`` so the choice is auditable. Two occurrences that rank
    identically still cancel out.
    """
    context_hits = _occurrences(text, context)
    if not context_hits:
        return SpanResolution(
            "ambiguous", detail=f"{detail}; context {context!r} is not in the text"
        )
    pairs: list[tuple[tuple[int, int, str], tuple[int, int], bool, int, bool]] = []
    for hit in hits:
        for span in context_hits:
            same_line = _same_line(text, hit[0], hit[1], span[0])
            if not same_line and not _within_window(text, hit, span):
                continue
            pairs.append(
                (
                    hit,
                    span,
                    same_line,
                    _distance((hit[0], hit[1]), span),
                    _same_sentence(text, (hit[0], hit[1]), span),
                )
            )
    if not pairs:
        return SpanResolution(
            "ambiguous",
            detail=(
                f"{detail}; no occurrence of the quote is next to an occurrence of the context"
            ),
        )

    def rank(pair: tuple[tuple[int, int, str], tuple[int, int], bool, int, bool]) -> tuple:
        return (0 if pair[2] else 1, pair[3], 0 if pair[4] else 1)

    best = min(rank(pair) for pair in pairs)
    winners = [pair for pair in pairs if rank(pair) == best]
    winning_hits = {(pair[0][0], pair[0][1]) for pair in winners}
    if len(winning_hits) != 1:
        return SpanResolution(
            "ambiguous",
            detail=(
                f"{detail}; {len(winning_hits)} occurrences of the quote are "
                "equally close to the context"
            ),
        )
    hit = winners[0][0]
    context_span = min(pair[1] for pair in winners if pair[0] == hit)
    if best[0] == 0:
        tie_break = "same_line"
    elif len({(pair[0][0], pair[0][1]) for pair in pairs if pair[3] == best[1]}) == 1:
        tie_break = "nearest"
    else:
        tie_break = "sentence"
    start, end, mode = hit
    matched = text[start:end]
    return SpanResolution(
        "resolved",
        SpanMatch(
            start,
            end,
            matched,
            mode,  # type: ignore[arg-type]
            1.0 if mode == "exact" else _ratio(quote, matched),
        ),
        disambiguation="context_window",
        scope="row",
        context_quote=context,
        context_span=context_span,
        tie_break=tie_break,
    )


def _context_part_hits(text: str, context: str) -> list[tuple[str, list[tuple[int, int]]]]:
    """The context's meaningful parts that occur in the text, with every hit.

    The model often concatenates several printed labels into one ``context``
    ("M.Sc. Nuclear Medicine, Second Year, Batch- 2024"); the whole string may
    never occur contiguously while each part does. Parts shorter than three
    characters and parts with no letter (a bare year) are dropped: they match
    everywhere and would not locate anything.
    """
    found: list[tuple[str, list[tuple[int, int]]]] = []
    for part in _context_parts(context):
        if len(part) < 3 or not any(char.isalpha() for char in part):
            continue
        hits = _occurrences(text, part)
        if hits:
            found.append((part, hits))
    return found


def _resolve_by_context_parts(
    text: str,
    quote: str,
    hits: list[tuple[int, int, str]],
    context: str,
    detail: str,
) -> SpanResolution | None:
    """Prefer the occurrence whose surrounding window prints the context's parts.

    The fourth rung, reached only when the whole context matched nothing (the
    ``context_unmatched`` case): the context is treated as absent, but the
    labels it copied still sit beside the occurrence the model meant. Each
    quote occurrence is scored by how many DISTINCT context parts occur on its
    line or inside its +/- ``CONTEXT_WINDOW_CHARS`` window; a unique best score
    of at least two parts resolves, anything less stays unresolved.

    Two parts are required because one common label ("2024", "Fees") is no
    location at all, and a tie is never broken: two occurrences with the same
    evidence cancel out exactly like the page and section rungs.
    """
    parts = _context_part_hits(text, context)
    if len(parts) < 2:
        return None
    scored: list[tuple[int, tuple[int, int, str], list[tuple[str, tuple[int, int]]]]] = []
    for hit in hits:
        matched = [
            (part, span)
            for part, spans in parts
            for span in spans
            if _within_window(text, hit, span)
        ]
        scored.append((len({part for part, _span in matched}), hit, matched))
    best = max(score for score, _hit, _matched in scored)
    winners = [item for item in scored if item[0] == best]
    if best < 2 or len(winners) != 1:
        return None
    _score, (start, end, mode), matched = winners[0]
    closest = min((span for _part, span in matched), key=lambda span: _distance((start, end), span))
    matched_quote = text[start:end]
    return SpanResolution(
        "resolved",
        SpanMatch(
            start,
            end,
            matched_quote,
            mode,  # type: ignore[arg-type]
            1.0 if mode == "exact" else _ratio(quote, matched_quote),
        ),
        disambiguation="context_window",
        scope="row",
        context_quote=context,
        context_span=closest,
        tie_break="context_parts",
    )


def _tag(resolution: SpanResolution, rule: Disambiguation) -> SpanResolution:
    return SpanResolution(
        resolution.status,
        resolution.match,
        resolution.detail,
        disambiguation=rule,
        scope=resolution.scope,
        page_no=resolution.page_no,
        scope_span=resolution.scope_span,
        scope_label=resolution.scope_label,
        context_quote=resolution.context_quote,
        context_span=resolution.context_span,
        row=resolution.row,
        row_span=resolution.row_span,
        header_span=resolution.header_span,
        column_uncertain=resolution.column_uncertain,
        context_unmatched=resolution.context_unmatched,
        tie_break=resolution.tie_break,
    )


# --------------------------------------------------------------------------- scope ladder
# Document-wide uniqueness is a design flaw on long documents: a 100-page
# annual report repeats "A" grade, "2024" and every programme name many times.
# When no row context was supplied, uniqueness is re-attempted on progressively
# wider instances of the narrowest exact boundary first (a table row, then the
# page, which is geometry, then the section, which is a printed heading). A
# scope instance qualifies only when it holds exactly ONE occurrence; two
# qualifying instances of the same width cancel out for value-uncertain fields
# — no positional tie-breaks, no "closest to top". The bounded window is the
# one rung with a nearest-match tie-break (same line, distance, sentence), and
# a text field whose value is occurrence-independent resolves as value_neutral.
# Occurrences outside every candidate instance (crossing a page boundary, or in
# no heading block) are not section/page candidates.


@dataclass(frozen=True)
class _PageBound:
    page_no: int | None
    start: int
    end: int


@dataclass(frozen=True)
class _SectionBound:
    page_no: int | None
    heading_text: str
    start: int
    end: int
    #: Outline level (W8 tree bounds); 0 for the flat W7 heuristic sections.
    level: int = 0
    #: Root→leaf breadcrumb of heading titles (W8 outline bounds only).
    path: tuple[str, ...] | None = None


def _page_bound(item: Any) -> _PageBound | None:
    if isinstance(item, Mapping):
        page = item.get("page", item.get("page_no"))
        start, end = (
            item.get("char_start", item.get("start")),
            item.get("char_end", item.get("end")),
        )
        if not isinstance(start, int) or not isinstance(end, int):
            return None
        return _PageBound(
            page_no=int(page) if isinstance(page, int) else None,
            start=start,
            end=end,
        )
    start = _attr(item, "char_start", None)
    end = _attr(item, "char_end", None)
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    page = _attr(item, "page", _attr(item, "page_no", None))
    return _PageBound(page_no=int(page) if isinstance(page, int) else None, start=start, end=end)


def _section_bound(item: Any) -> _SectionBound | None:
    if isinstance(item, Mapping):
        start, end = item.get("char_start"), item.get("char_end")
        heading = item.get("heading_text")
        if not isinstance(start, int) or not isinstance(end, int) or not heading:
            return None
        page = item.get("page_no", item.get("page"))
        level = item.get("level")
        path = item.get("path")
        return _SectionBound(
            page_no=int(page) if isinstance(page, int) else None,
            heading_text=str(heading),
            start=start,
            end=end,
            level=int(level) if isinstance(level, int) and not isinstance(level, bool) else 0,
            path=tuple(str(title) for title in path) if isinstance(path, (list, tuple)) else None,
        )
    start = _attr(item, "char_start", None)
    end = _attr(item, "char_end", None)
    heading = _attr(item, "heading_text", None)
    if not isinstance(start, int) or not isinstance(end, int) or not heading:
        return None
    page = _attr(item, "page_no", None)
    level = _attr(item, "level", 0)
    path = _attr(item, "path", None)
    return _SectionBound(
        page_no=int(page) if isinstance(page, int) else None,
        heading_text=str(heading),
        start=start,
        end=end,
        level=int(level) if isinstance(level, int) and not isinstance(level, bool) else 0,
        path=tuple(str(title) for title in path) if isinstance(path, (list, tuple)) else None,
    )


def _normalise_pages(pages: Sequence[Any] | None) -> list[_PageBound]:
    bounds = [bound for item in (pages or ()) if (bound := _page_bound(item)) is not None]
    return sorted(bounds, key=lambda bound: bound.start)


def _normalise_sections(sections: Sequence[Any] | None) -> _SectionBounds:
    bounds = [bound for item in (sections or ()) if (bound := _section_bound(item)) is not None]
    ordered = sorted(bounds, key=lambda bound: bound.start)
    # Parent index per bound: the nearest shallower bound to its left. In a
    # proper outline this is exactly the ancestor, so the narrowest-containing
    # lookup walks parents directly — no sibling rescan per claim.
    parents: list[int | None] = []
    stack: list[int] = []
    for index, bound in enumerate(ordered):
        while stack and ordered[stack[-1]].level >= bound.level:
            stack.pop()
        parents.append(stack[-1] if stack and ordered[stack[-1]].level > 0 else None)
        stack.append(index)
    return _SectionBounds(tuple(ordered), tuple(parents))


@dataclass(frozen=True)
class _SectionBounds:
    """Sorted section bounds with a precomputed parent chain.

    Quacks like ``Sequence[_SectionBound]`` for the rung code; adds the
    bisect-able starts and the parent indexes the containment lookup walks.
    """

    bounds: tuple[_SectionBound, ...]
    parents: tuple[int | None, ...]
    starts: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.starts:
            object.__setattr__(self, "starts", tuple(bound.start for bound in self.bounds))

    def __len__(self) -> int:
        return len(self.bounds)

    def __getitem__(self, index: Any) -> _SectionBound:
        return self.bounds[index]

    def __iter__(self) -> Iterator[_SectionBound]:
        return iter(self.bounds)

    def containing(self, start: int, end: int) -> _SectionBound | None:
        """The narrowest bound fully containing ``[start, end)``."""
        index = bisect_right(self.starts, start) - 1
        if index < 0:
            return None
        cursor: int | None = index
        while cursor is not None:
            bound = self.bounds[cursor]
            if bound.start <= start and end <= bound.end:
                return bound
            if bound.level <= 0:
                # Flat bounds are non-overlapping: nothing shallower contains.
                return None
            cursor = self.parents[cursor]
        return None


def _page_containing(start: int, end: int, pages: Sequence[_PageBound]) -> _PageBound | None:
    for page in pages:
        if page.start <= start and end <= page.end:
            return page
    return None


def _section_containing(
    start: int, end: int, sections: Sequence[_SectionBound]
) -> _SectionBound | None:
    """The **narrowest** section fully containing ``[start, end)``.

    With W8 tree bounds the containing nodes form a single ancestor chain and
    the deepest one starts last, so the walk goes parent-ward in O(depth); a
    straddling span can still sit inside a shallower ancestor, which the walk
    reaches exactly. Flat W7 bounds (level 0) are non-overlapping, so the
    first containing bound is both narrowest and only.
    """
    bounds = (
        sections if isinstance(sections, _SectionBounds) else _normalise_sections(list(sections))
    )
    return bounds.containing(start, end)


def _line_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for line in text.splitlines(keepends=True):
        spans.append((start, start + len(line)))
        start += len(line)
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _boilerplate_spans(text: str, pages: Sequence[_PageBound]) -> list[tuple[int, int]]:
    """Line spans that repeat across a large fraction of pages.

    A running header/footer is printed verbatim on every page: it is layout,
    not evidence, and must not count as a page-rung occurrence. A line with no
    letters (a bare number) is never boilerplate: a repeated value may still be
    the only evidence.
    """
    if len(pages) < BOILERPLATE_MIN_PAGES:
        return []
    pages_by_key: dict[str, set[int]] = {}
    for start, end in _line_spans(text):
        line = text[start:end].strip()
        if not any(char.isalpha() for char in line):
            continue
        key = _cell_norm(line)
        if len(key) < 4:
            continue
        page = _page_containing(start, end, pages)
        if page is None:
            continue
        pages_by_key.setdefault(key, set()).add(
            page.page_no if page.page_no is not None else id(page)
        )
    threshold = max(BOILERPLATE_MIN_PAGES, math.ceil(len(pages) * BOILERPLATE_PAGE_FRACTION))
    boilerplate = {key for key, seen in pages_by_key.items() if len(seen) >= threshold}
    if not boilerplate:
        return []
    spans: list[tuple[int, int]] = []
    for start, end in _line_spans(text):
        line = text[start:end].strip()
        if line and _cell_norm(line) in boilerplate:
            spans.append((start, end))
    return spans


def _resolve_in_page(
    text: str, quote: str, hits: list[tuple[int, int, str]], pages: Sequence[_PageBound]
) -> SpanResolution:
    """Rung (c): exactly one page holds exactly one occurrence of the quote.

    Pages holding two or more occurrences are not candidates; they do not
    block, they simply cannot resolve. More than one qualifying page is the
    two-occurrences-share-the-scope case and stays ambiguous. Running
    headers/footers are boilerplate and are excluded first: their repetition is
    layout, not evidence.
    """
    boilerplate = _boilerplate_spans(text, pages)
    if boilerplate:
        hits = [
            hit
            for hit in hits
            if not any(start <= hit[0] and hit[1] <= end for start, end in boilerplate)
        ]
    per_page: list[tuple[_PageBound, list[tuple[int, int, str]]]] = []
    for hit in hits:
        page = _page_containing(hit[0], hit[1], pages)
        if page is None:
            continue
        for entry in per_page:
            if entry[0] == page:
                entry[1].append(hit)
                break
        else:
            per_page.append((page, [hit]))
    candidates = [(page, page_hits[0]) for page, page_hits in per_page if len(page_hits) == 1]
    if len(candidates) != 1:
        detail = (
            "no page holds exactly one occurrence of the quote"
            if not candidates
            else f"{len(candidates)} pages hold exactly one occurrence of the quote"
        )
        return SpanResolution("ambiguous", detail=detail)
    page, (start, end, mode) = candidates[0]
    matched = text[start:end]
    return SpanResolution(
        "resolved",
        SpanMatch(
            start,
            end,
            matched,
            mode,  # type: ignore[arg-type]
            1.0 if mode == "exact" else _ratio(quote, matched),
        ),
        disambiguation="unique_page",
        scope="page",
        page_no=page.page_no,
        scope_span=(page.start, page.end),
    )


def _resolve_in_section(
    text: str,
    quote: str,
    hits: list[tuple[int, int, str]],
    sections: Sequence[_SectionBound],
    pages: Sequence[_PageBound],
) -> SpanResolution:
    """Rung (d): exactly one printed-heading block holds exactly one occurrence.

    Reached only when no page qualifies. A section candidate must hold exactly
    one occurrence; occurrences outside every heading block are invisible to
    this rung (they have no section identity, so attributing them would be a
    guess). Two qualifying sections cancel out. With W8 tree bounds each
    occurrence is attributed to its **narrowest** containing node, so nested
    sections never double-count one occurrence.
    """
    per_section: list[tuple[_SectionBound, list[tuple[int, int, str]]]] = []
    for hit in hits:
        section = _section_containing(hit[0], hit[1], sections)
        if section is None:
            continue
        for entry in per_section:
            if entry[0] == section:
                entry[1].append(hit)
                break
        else:
            per_section.append((section, [hit]))
    candidates = [
        (section, section_hits[0])
        for section, section_hits in per_section
        if len(section_hits) == 1
    ]
    if len(candidates) != 1:
        detail = (
            "no section holds exactly one occurrence of the quote"
            if not candidates
            else f"{len(candidates)} sections hold exactly one occurrence of the quote"
        )
        return SpanResolution("ambiguous", detail=detail)
    section, (start, end, mode) = candidates[0]
    matched = text[start:end]
    page = _page_containing(start, end, pages) if pages else None
    return SpanResolution(
        "resolved",
        SpanMatch(
            start,
            end,
            matched,
            mode,  # type: ignore[arg-type]
            1.0 if mode == "exact" else _ratio(quote, matched),
        ),
        disambiguation="unique_section",
        scope="section",
        page_no=page.page_no if page is not None else section.page_no,
        scope_span=(section.start, section.end),
        scope_label=section.heading_text,
        scope_path=section.path,
    )


def _first_occurrence(text: str, needle: str, start: int) -> tuple[int, int] | None:
    """First exact occurrence of ``needle`` at/after ``start``, else canonical."""
    position = text.find(needle, start)
    if position != -1:
        return position, position + len(needle)
    hits = _occurrences(text[start:], needle)
    if not hits:
        return None
    return start + hits[0][0], start + hits[0][1]


def _row_spans(text: str, tables: list[Any]) -> list[tuple[int, int, int, int]]:
    """Locate each table row in the text: ``(table, row, start, end)``.

    Cells print in row order, so one cursor walks the document: a row is
    located only when every non-empty cell is found in order after the previous
    row. A row that cannot be located is dropped, never guessed.
    """
    located: list[tuple[int, int, int, int]] = []
    cursor = 0
    for table_index, table in enumerate(tables):
        for row_index, row in enumerate(_rows_of(table)):
            cells = [cell for cell in row if _cell_norm(cell)]
            if not cells:
                continue
            start: int | None = None
            end = cursor
            probe = cursor
            for cell in cells:
                found = _first_occurrence(text, cell, probe)
                if found is None:
                    start = None
                    break
                if start is None:
                    start = found[0]
                end = found[1]
                probe = found[1]
            if start is None:
                continue
            located.append((table_index, row_index, start, end))
            cursor = end
    return located


def _resolve_in_unique_row(
    text: str, quote: str, hits: list[tuple[int, int, str]], tables: list[Any]
) -> SpanResolution:
    """Rung (b'): exactly one table row holds exactly one occurrence.

    Table geometry is a location even when the model supplied no context: a
    row that is the only row printing the quote, and prints it once, pins the
    span to that row (the row identity is recorded). Two rows, or two
    occurrences in one row, cancel out.
    """
    inside: list[tuple[int, int, list[tuple[int, int, str]], int, int]] = []
    for table_index, row_index, start, end in _row_spans(text, tables):
        row_hits = [hit for hit in hits if start <= hit[0] and hit[1] <= end]
        if row_hits:
            inside.append((table_index, row_index, row_hits, start, end))
    if len(inside) != 1:
        return SpanResolution(
            "ambiguous",
            detail=(
                "no table row holds an occurrence of the quote"
                if not inside
                else f"{len(inside)} table rows hold an occurrence of the quote"
            ),
        )
    table_index, row_index, row_hits, start, _end = inside[0]
    if len(row_hits) != 1:
        return SpanResolution(
            "ambiguous",
            detail=f"{len(row_hits)} occurrences of the quote fall in one table row",
        )
    hit = row_hits[0]
    identity, row_span, uncertain, header_span = _identity_for_row(
        text,
        tables,
        table_index,
        row_index,
        _rows_of(tables[table_index])[row_index],
        quote,
        (hit[0], hit[1]),
        start,
    )
    matched = text[hit[0] : hit[1]]
    return SpanResolution(
        "resolved",
        SpanMatch(
            hit[0],
            hit[1],
            matched,
            hit[2],  # type: ignore[arg-type]
            1.0 if hit[2] == "exact" else _ratio(quote, matched),
        ),
        disambiguation="unique_row",
        scope="row",
        row=identity,
        row_span=row_span,
        header_span=header_span,
        column_uncertain=uncertain,
    )


def _standalone_number(text: str, hit: tuple[int, int]) -> bool:
    """Whether a numeric span is a whole printed token, not part of a longer one.

    ``8500`` must not anchor inside ``18500`` or ``8500.50``: a neighbouring
    digit continues it, and a neighbouring decimal point/grouping comma only
    counts when a digit follows. Ordinary punctuation (a trailing comma or
    full stop) is a boundary.
    """
    start, end = hit
    if start > 0 and text[start - 1].isdigit():
        return False
    if end < len(text) and text[end].isdigit():
        return False
    if end + 1 < len(text) and text[end] in ".," and text[end + 1].isdigit():
        return False
    return not (start >= 2 and text[start - 1] in ".," and text[start - 2].isdigit())


#: A canonical numeric token (see ``_cell_norm``): optional sign, optional
#: currency code, digits with optional decimal part, optional ``%``.
#: Grouping commas are already removed by canonicalisation, but the class
#: keeps them so the definition reads on the printed form too.
_NUMERIC_TOKEN_NORM = re.compile(
    r"^[+-]?(?:(?:INR|USD|GBP|EUR|AUD|CAD|AED|SGD|JPY|CHF)\s*)?\d[\d,]*(?:\.\d+)?%?$"
)


def _numeric_occurrence_is_standalone(haystack: str, needle: str, start: int, end: int) -> bool:
    """Whether one numeric occurrence is a whole token in ``haystack``.

    Precise boundary definition (canonical text, occurrence ``[start, end)``):

    * a neighbouring digit continues the number — ``20`` inside ``1200``,
      ``2026`` inside ``12026`` — so either side being a digit rejects;
    * a neighbouring ``.``/``,`` rejects only when it joins digits: on the
      right when a digit follows it (``20`` in ``20.5``), on the left when a
      digit precedes it (``5`` in ``20.5``). A trailing sentence ``.``/``,``
      (space or end beyond it) is ordinary punctuation, a boundary;
    * a ``+``/``-`` directly attached at a token start (string start, or
      preceded by a non-alphanumeric, non-``.`` character) is the sign of
      the printed token: an unsigned needle there is a *different* signed
      token (``20`` in ``-20``/``+20`` rejects; needle ``-20`` in ``-20``
      passes). A sign/hyphen preceded by an alphanumeric character is a
      range or word separator (``27`` in ``2026-27``), a boundary.
    """
    if start > 0:
        left = haystack[start - 1]
        if left.isdigit():
            return False
        if left in ".," and start >= 2 and haystack[start - 2].isdigit():
            return False
        if left in "+-":
            if needle[:1] in "+-":
                return False
            if start == 1 or not (haystack[start - 2].isalnum() or haystack[start - 2] == "."):
                return False
    if end < len(haystack):
        right = haystack[end]
        if right.isdigit():
            return False
        if right in ".," and end + 1 < len(haystack) and haystack[end + 1].isdigit():
            return False
    return True


def _value_occurs_as_token(value_text: Any, span_text: str) -> bool:
    """Whether ``value_text`` occurs in ``span_text`` as a whole token.

    Both sides are canonicalised (``_cell_norm``: currency codes, grouping
    commas between digits, whitespace), so a row cell printed as
    ``INR 8,500.00`` matches the same printed token in the span, while
    ``20`` inside ``batch 1200`` is not that token. An occurrence counts
    only when it is not flanked into a larger token of the same class:

    * numeric needle (``_NUMERIC_TOKEN_NORM``): ``_numeric_occurrence_is_standalone``;
    * textual needle: neither neighbour may be alphanumeric.

    An empty needle keeps the prior containment behaviour (``""`` occurs
    in every span); callers invoke this only for a non-empty row cell.
    """
    needle = _cell_norm(value_text)
    if not needle:
        return True
    haystack = _cell_norm(span_text)
    numeric = _NUMERIC_TOKEN_NORM.match(needle) is not None
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        if numeric:
            if _numeric_occurrence_is_standalone(haystack, needle, start, end):
                return True
        elif not (
            (start > 0 and haystack[start - 1].isalnum())
            or (end < len(haystack) and haystack[end].isalnum())
        ):
            return True
        start = haystack.find(needle, start + 1)
    return False


def _row_prints_quote(row_text: str, quote_norm: str, header_text: str = "") -> bool:
    """Whether every token of the quote appears in the row text, in order.

    A row prints its cells with separators and may interleave a currency cell
    between the label and the number ("Hostel Fee" | "INR 8500.00"), so the
    quote is matched as an ordered token subsequence, never as one contiguous
    string. Order is required: a row that prints the number before the label
    is not this quote's row. A currency code the row itself does not print may
    come from the row's column header ("Rs. 300000" under "Amount (Rs.)"):
    that is the same printed declaration, never a default.
    """
    position = 0
    for token in quote_norm.split():
        found = row_text.find(token, position)
        if found == -1:
            if _CURRENCY_CODE.fullmatch(token) and token in header_text:
                continue
            return False
        position = found + len(token)
    return True


def _compose_row_span(
    text: str,
    quote: str,
    tables: list[Any],
    row_scope: Sequence[tuple[int, int]],
    detail: str,
) -> SpanResolution:
    """Resolve a label+value quote that is not contiguous to one row's value cell.

    A table prints a row's label and its number in separate cells ("Hostel Fee"
    then "8500.00"), so a model that quotes the label+value pair verbatim-in-
    spirit never matches the document text. This rung composes the quote from
    the cells of exactly one row in ``row_scope`` and publishes only the row's
    numeric value cell -- a verbatim document sub-span -- with the row anchor
    recorded (``disambiguation: table_row``). It never publishes the composed
    quote itself: a non-verbatim quote is not evidence.
    """
    quote_norm = _cell_norm(quote)
    if not quote_norm or _NUMBER.search(quote_norm) is None:
        return SpanResolution("ambiguous", detail=f"{detail}; the quote is not a table value")
    header_text = {
        table_index: " ".join(
            _cell_norm(cell)
            for header in sorted(_header_rows(table))
            for cell in (_rows_of(table)[header] if header < len(_rows_of(table)) else [])
            if _cell_norm(cell)
        )
        for table_index, table in enumerate(tables)
    }
    candidates = [
        (table_index, row_index)
        for table_index, row_index in row_scope
        if row_index < len(_rows_of(tables[table_index]))
        and _row_prints_quote(
            " ".join(
                _cell_norm(cell)
                for cell in _rows_of(tables[table_index])[row_index]
                if _cell_norm(cell)
            ),
            quote_norm,
            header_text[table_index],
        )
    ]
    if len(candidates) != 1:
        reason = (
            "no table row prints the quote's cells"
            if not candidates
            else f"{len(candidates)} table rows print the quote's cells"
        )
        return SpanResolution("ambiguous", detail=f"{detail}; {reason}")
    table_index, row_index = candidates[0]
    row = _rows_of(tables[table_index])[row_index]
    value_cell = _value_cell_for(row, quote)
    if not value_cell:
        return SpanResolution(
            "ambiguous", detail=f"{detail}; the row has no numeric value cell to anchor"
        )
    located = next(
        (
            (start, end)
            for table, index, start, end in _row_spans(text, tables)
            if (table, index) == (table_index, row_index)
        ),
        None,
    )
    if located is None:
        return SpanResolution(
            "ambiguous", detail=f"{detail}; the row cannot be located verbatim in the text"
        )
    row_start, row_end = located
    cell_hits = [
        hit
        for hit in _occurrences(text, value_cell)
        if row_start <= hit[0] and hit[1] <= row_end and _standalone_number(text, hit)
    ]
    if len(cell_hits) != 1:
        return SpanResolution(
            "ambiguous",
            detail=(
                f"{detail}; the row's value cell {value_cell!r} occurs "
                f"{len(cell_hits)} times in the row"
            ),
        )
    start, end = cell_hits[0]
    header, uncertain = _column_header_for(tables, table_index, row_index, value_cell)
    labels = [cell.strip() for cell in row if cell.strip() and not _is_numeric_cell(cell)]
    identity = RowIdentity(
        table_index=table_index,
        table_page=_attr(tables[table_index], "page", None),
        row_index=row_index,
        row_label=labels[-1] if labels else None,
        column_header=header,
        value_cell=value_cell,
    )
    matched = text[start:end]
    return SpanResolution(
        "resolved",
        SpanMatch(start, end, matched, "normalised", _ratio(quote, matched)),
        disambiguation="table_row",
        scope="row",
        row=identity,
        row_span=(row_start, row_end),
        header_span=_header_span_for(text, tables, table_index, row_index),
        column_uncertain=uncertain,
    )


def _all_rows(tables: list[Any]) -> list[tuple[int, int]]:
    return [
        (table_index, row_index)
        for table_index, table in enumerate(tables)
        for row_index in range(len(_rows_of(table)))
    ]


def _resolve_scoped(
    text: str,
    quote: str,
    detail: str,
    *,
    context: str | None,
    tables: list[Any] | None,
    pages: Sequence[Any] | None,
    sections: Sequence[Any] | None,
    window_pages: Sequence[Any] | None = None,
    window_sections: Sequence[Any] | None = None,
) -> SpanResolution:
    """The narrowest-first ladder for an ambiguous quote.

    Row context first (a table block, else the bounded window) — table rows
    win over any page-level match. A context that was supplied and occurs in
    the document but failed is a contradiction and is never widened past. A
    context that matches nothing is treated as absent (``context_unmatched``):
    first the occurrence whose window prints the most of the context's parts is
    preferred (a unique best of at least two parts), then the ladder continues.
    The originating chunk window's page/section scope runs next, before the
    full-text unique-page search: a generic quote the model quoted from that
    window resolves to its one occurrence inside the window, and a quote
    absent from the window is ``ambiguous`` (its occurrences elsewhere cannot
    be told apart), never widened past the window the model actually saw.
    Without a usable context or window: unique table row, page scope (exact
    geometry), section scope (printed headings), then UNKNOWN.
    """
    context_text = (context or "").strip()
    hits = _quote_occurrences(text, quote)
    if not hits:
        return SpanResolution("ambiguous", detail=detail)
    notes: list[str] = []
    context_unmatched = False
    if context_text:
        if tables:
            block = _table_block(text, context_text, tables)
            if block is not None:
                return _resolve_in_block(text, quote, block, tables, detail)
        window = _resolve_in_window(text, quote, hits, context_text, detail)
        if window.status == "resolved":
            return window
        if _context_matches(text, context_text, tables):
            return window
        # The whole context matched nothing: it cannot point anywhere, so it
        # is treated as absent - but the labels it copied may still sit beside
        # the intended occurrence. Prefer the occurrence whose window prints
        # the most of them; a tie is never broken.
        partial = _resolve_by_context_parts(text, quote, hits, context_text, detail)
        if partial is not None:
            return partial
        context_unmatched = True
        notes.append(
            f"context {context_text!r} matched nothing in the document "
            "(context_unmatched); treated as absent"
        )
    window_page_bounds = _normalise_pages(window_pages)
    window_section_bounds = _normalise_sections(window_sections)
    if window_page_bounds or len(window_section_bounds):
        in_window = [
            hit
            for hit in hits
            if _page_containing(hit[0], hit[1], window_page_bounds) is not None
            or _section_containing(hit[0], hit[1], window_section_bounds) is not None
        ]
        if not in_window:
            # Honest label: the quote is absent from the window it was quoted
            # from but occurs elsewhere (possibly many times). That is an
            # ambiguous span — which occurrence the model meant cannot be
            # known — never an unresolved one, and never widened past.
            return SpanResolution(
                "ambiguous",
                detail=(
                    f"{detail}; quote absent from originating window but occurs "
                    f"{len(hits)} time(s) elsewhere in the text"
                ),
                context_unmatched=context_unmatched,
            )
        if len(in_window) == 1:
            start, end, mode = in_window[0]
            matched = text[start:end]
            page = _page_containing(start, end, window_page_bounds)
            section = _section_containing(start, end, window_section_bounds)
            return SpanResolution(
                "resolved",
                SpanMatch(
                    start,
                    end,
                    matched,
                    mode,  # type: ignore[arg-type]
                    1.0 if mode == "exact" else _ratio(quote, matched),
                ),
                disambiguation="unique_window",
                scope="window",
                page_no=(
                    page.page_no
                    if page is not None
                    else (section.page_no if section is not None else None)
                ),
                scope_span=(
                    (page.start, page.end)
                    if page is not None
                    else ((section.start, section.end) if section is not None else None)
                ),
                scope_label=section.heading_text if section is not None else None,
                scope_path=section.path if section is not None else None,
                context_unmatched=context_unmatched,
            )
        # Several occurrences inside the window: the remaining rungs only
        # ever see window hits, so a full-text page/section match outside the
        # originating window can never be published for this quote.
        hits = in_window
    page_bounds = _normalise_pages(pages)
    section_bounds = _normalise_sections(sections)
    if tables:
        row_attempt = _resolve_in_unique_row(text, quote, hits, tables)
        if row_attempt.status == "resolved":
            return replace(row_attempt, context_unmatched=context_unmatched)
        notes.append(row_attempt.detail)
        if _NUMBER.search(_cell_norm(quote)):
            # A label+value quote printed in separate cells is composed from
            # exactly one row; only the row's verbatim value cell is published.
            composed = _compose_row_span(text, quote, tables, _all_rows(tables), detail)
            if composed.status == "resolved":
                return replace(composed, context_unmatched=context_unmatched)
    if page_bounds:
        page_attempt = _resolve_in_page(text, quote, hits, page_bounds)
        if page_attempt.status == "resolved":
            return replace(page_attempt, context_unmatched=context_unmatched)
        notes.append(page_attempt.detail)
    if section_bounds:
        section_attempt = _resolve_in_section(text, quote, hits, section_bounds, page_bounds)
        if section_attempt.status == "resolved":
            return replace(section_attempt, context_unmatched=context_unmatched)
        notes.append(section_attempt.detail)
    if not context_text:
        notes.insert(0, "no row context was supplied")
    return SpanResolution(
        "ambiguous",
        detail="; ".join([detail, *notes]),
        context_unmatched=context_unmatched,
    )


def _with_scope(
    resolution: SpanResolution,
    *,
    scope: ResolutionScope,
    disambiguation: Disambiguation | None = None,
    page_no: int | None = None,
    scope_span: tuple[int, int] | None = None,
    scope_label: str | None = None,
    scope_path: tuple[str, ...] | None = None,
) -> SpanResolution:
    return SpanResolution(
        resolution.status,
        resolution.match,
        resolution.detail,
        disambiguation=disambiguation or resolution.disambiguation,
        scope=scope,
        page_no=page_no if page_no is not None else resolution.page_no,
        scope_span=scope_span if scope_span is not None else resolution.scope_span,
        scope_label=scope_label if scope_label is not None else resolution.scope_label,
        scope_path=scope_path if scope_path is not None else resolution.scope_path,
        context_quote=resolution.context_quote,
        context_span=resolution.context_span,
        row=resolution.row,
        row_span=resolution.row_span,
        header_span=resolution.header_span,
        column_uncertain=resolution.column_uncertain,
        context_unmatched=resolution.context_unmatched,
        tie_break=resolution.tie_break,
    )


def _page_of_span(
    start: int, end: int, pages: Sequence[_PageBound] | None
) -> tuple[int | None, tuple[int, int]] | None:
    """The page holding a fully-contained span, plus the page's own span."""
    for page in pages or ():
        if page.start <= start and end <= page.end:
            return (page.page_no, (page.start, page.end))
    return None


def resolve_quote(
    text: str,
    quote: str,
    *,
    context: str | None = None,
    tables: list[Any] | None = None,
    pages: Sequence[Any] | None = None,
    sections: Sequence[Any] | None = None,
    repair: bool = True,
    value_kind: str | None = None,
    window_pages: Sequence[Any] | None = None,
    window_sections: Sequence[Any] | None = None,
    fuzzy_threshold: float | None = FUZZY_THRESHOLD,
) -> SpanResolution:
    """Resolve a quote to a unique document span, deterministically.

    Precedence (the W7 scope ladder): an exact unique quote (``scope=document``);
    a canonical unique quote; a fuzzy unique quote at ``fuzzy_threshold``
    similarity (publishing the matched document substring, never the
    model's near-miss string); the optional ``context`` (table block first,
    bounded window second — ``scope=row``, table rows win over any page-level
    match); then, only when no context was supplied, page scope
    (``unique_page``, the page number is recorded) and section scope
    (``unique_section``, the heading is recorded). An unresolved quote that is
    a label+value pair printed in separate table cells is composed from one row
    (``table_row``) before the repair pass. Nothing here tries a second
    candidate after the first fails: a row that cannot be located is
    ``ambiguous_span``, and a failed context is never widened past.

    ``pages`` are the document's page spans (``PageSpan``-like: ``page``,
    ``char_start``, ``char_end``); ``sections`` are printed heading blocks
    (``SectionGeometry``-like: ``heading_text``, ``char_start``, ``char_end``).
    Both affect uniqueness only: the returned offsets stay absolute document
    offsets.

    ``value_kind`` is the field's declared unit kind. For a ``date`` field the
    one repair pass additionally tries the document's own spelling of the date
    the quote names (see :func:`_date_repair_candidates`): a quote joining
    interleaved table-cell fragments cannot occur verbatim, but the printed date
    it names can, and no other field kind is widened this way.

    ``window_pages``/``window_sections`` are the originating chunk window's
    page/section bounds (same coordinates as ``text``): the first scoped
    disambiguation for a generic quote, ahead of the full-text page search.

    ``fuzzy_threshold`` (default ``FUZZY_THRESHOLD`` = 0.95, brief §9) gates
    the fuzzy rung; ``None`` disables it. A fuzzy resolution publishes the
    matched document substring with mode ``fuzzy``, so its span resolves
    exactly in ``text``.
    """
    raw = (quote or "").strip()
    if not raw:
        return SpanResolution("unresolved", detail="empty quote")
    page_bounds = _normalise_pages(pages)
    resolution = _match_exact(text, raw)
    if resolution.status == "resolved":
        return _finish(resolution, "unique", "document", page_bounds)
    if resolution.status == "unresolved":
        canonical = _match_canonical(text, raw)
        if canonical.status == "resolved":
            return _finish(canonical, "unique", "document", page_bounds)
        resolution = canonical
    if resolution.status == "ambiguous":
        return _resolve_scoped(
            text,
            raw,
            resolution.detail,
            context=context,
            tables=tables,
            pages=pages,
            sections=sections,
            window_pages=window_pages,
            window_sections=window_sections,
        )
    if resolution.status == "unresolved" and fuzzy_threshold is not None:
        fuzzy = _match_fuzzy(text, raw, fuzzy_threshold)
        if fuzzy.status == "resolved":
            return _finish(fuzzy, "fuzzy", "document", page_bounds)
        if fuzzy.status == "ambiguous":
            # Two near-identical windows: the quote cannot be attributed to
            # one of them, exactly like an exact multi-occurrence quote.
            return fuzzy
        resolution = replace(resolution, detail=f"{resolution.detail}; {fuzzy.detail}")
    if resolution.status == "unresolved" and tables and _NUMBER.search(_cell_norm(raw)):
        # A label+value quote the table prints in separate cells never matches
        # contiguously. Compose it from one row (the context's block when the
        # context names one) and publish only that row's verbatim value cell.
        context_text = (context or "").strip()
        block = _table_block(text, context_text, tables) if context_text else None
        row_scope = (
            [(block.table_index, row_index) for row_index in range(block.first_row, block.last_row)]
            if block is not None
            else _all_rows(tables)
        )
        composed = _compose_row_span(text, raw, tables, row_scope, resolution.detail)
        if composed.status == "resolved":
            if block is not None:
                composed = replace(
                    composed,
                    context_quote=block.context_text,
                    context_span=(block.start, block.start + len(block.context_text)),
                )
            return _finish(composed, "table_row", "row", page_bounds)
        resolution = replace(resolution, detail=f"{resolution.detail}; {composed.detail}")
    if not repair:
        return resolution

    def _try(candidates: list[str], *, scope_on_candidate: bool = False) -> SpanResolution | None:
        for candidate in candidates:
            for helper in (_match_exact, _match_canonical):
                repaired = helper(text, candidate)
                if repaired.status == "ambiguous":
                    return _resolve_scoped(
                        text,
                        candidate if scope_on_candidate else raw,
                        repaired.detail,
                        context=context,
                        tables=tables,
                        pages=pages,
                        sections=sections,
                        window_pages=window_pages,
                        window_sections=window_sections,
                    )
                if repaired.status == "resolved" and repaired.match is not None:
                    unique = SpanResolution(
                        "resolved",
                        SpanMatch(
                            repaired.match.start,
                            repaired.match.end,
                            repaired.match.quote,
                            "repaired",
                            repaired.match.ratio,
                        ),
                    )
                    return _finish(unique, "unique", "document", page_bounds)
        return None

    attempted = _try(_repair_candidates(raw))
    if attempted is not None:
        return attempted
    if value_kind == "date":
        # A date's evidence is the printed date itself: when the quote joins
        # fragments of interleaved table cells it cannot occur verbatim, but the
        # document's own spelling of the same day (or month) can. Only date
        # fields get this pass, and only a printed token is ever searched.
        date_attempt = _try(_date_repair_candidates(text, raw), scope_on_candidate=True)
        if date_attempt is not None:
            return date_attempt
    return resolution


def _finish(
    resolution: SpanResolution,
    rule: Disambiguation,
    scope: ResolutionScope,
    page_bounds: Sequence[_PageBound],
) -> SpanResolution:
    """Tag a resolved span with its scope and, when known, its page.

    ``scope_span`` is left to the rung that found the span (the page rung and
    the section rung record their page/section instance); a document- or
    row-scoped span's location provenance already lives in ``row_span`` /
    ``context_span``.
    """
    tagged = _tag(resolution, rule)
    tagged = _with_scope(tagged, scope=scope)
    if tagged.match is not None:
        located = _page_of_span(tagged.match.start, tagged.match.end, page_bounds)
        if located is not None and located[0] is not None:
            tagged = _with_scope(tagged, scope=scope, page_no=located[0])
    return tagged


# --------------------------------------------------------------------------- parsing


def parse_number(value: JsonScalar | None) -> float | None:
    """Parse a printed number; ``None`` when it needs a human (lakh/crore, text)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    clean, _ = canonicalise(str(value).strip())
    clean = re.sub(r"^(?:INR|USD|GBP|EUR|AUD|CAD|AED|SGD|JPY|CHF)\s*", "", clean).strip()
    clean = clean.replace("_", "").strip()
    clean = re.sub(r"\s*%$", "", clean).strip()
    clean = re.sub(r"\s*percent$", "", clean, flags=re.I).strip()
    match = re.match(r"^(?P<number>[-+]?\d[\d,]*(?:\.\d+)?)\s*(?P<rest>.*)$", clean)
    if match is None:
        return None
    if _MAGNITUDE.search(match.group("rest")):
        return None
    try:
        return float(match.group("number").replace(",", ""))
    except ValueError:
        return None


def _as_claim_value(number: float) -> int | float:
    return int(number) if float(number).is_integer() else number


def _first_number(text: str) -> float | None:
    match = _NUMBER.search(text)
    if match is None:
        return None
    return float(match.group(0))


def _looks_like_year(text: str, match: re.Match[str]) -> bool:
    """A printed year (``2024``) or the short half of a year range (``2024-25``)."""
    token = match.group(0)
    if token.isdigit() and len(token) == 4 and 1900 <= int(token) <= 2100:
        return True
    if len(token) <= 2 and match.start() >= 5:
        return bool(re.fullmatch(r"\d{4}-", text[match.start() - 5 : match.start()]))
    return False


def _adjacent_currency(text: str, match: re.Match[str]) -> bool:
    """A currency code immediately before/after a token (``INR 2024`` is money)."""
    before = text[: match.start()].rstrip()
    after = text[match.end() :].lstrip()
    return bool(_CURRENCY_CODE.search(before[-6:]) or _CURRENCY_CODE.search(after[:6]))


def _money_amounts(
    clean: str, *, magnitude_context: bool = False
) -> list[tuple[float, re.Match[str]]]:
    """Distinct money amounts a canonicalised span prints.

    A number is a money amount when it carries a currency or magnitude next to
    it, has at least three digits, or is decimal. Years, year-range fragments
    and numbers followed by a duration/rate/count unit (``2 years``, ``18%``)
    are not amounts. Duplicates by value collapse: the same amount printed
    twice is one amount, two different amounts are ambiguous.

    ``magnitude_context`` is set when a header/caption declares the money unit
    (LPA): a short decimal cell (``9.3``) is then an amount even though the
    token itself carries neither currency nor magnitude.
    """
    amounts: list[tuple[float, re.Match[str]]] = []
    seen: set[float] = set()
    for match in _NUMBER.finditer(clean):
        value = float(match.group(0))
        if value in seen:
            continue
        if _looks_like_year(clean, match) and not _adjacent_currency(clean, match):
            continue
        if _NON_MONEY_UNIT_AFTER.match(clean, match.end()):
            continue
        before = clean[max(0, match.start() - 12) : match.start()]
        after = clean[match.end() : match.end() + 12]
        has_currency = bool(_CURRENCY_CODE.search(before) or _CURRENCY_CODE.search(after))
        following = after.lstrip()
        has_magnitude = _MAGNITUDE.match(following) is not None or _LPA.match(following) is not None
        if not (
            has_currency
            or has_magnitude
            or magnitude_context
            or sum(ch.isdigit() for ch in match.group(0)) >= 3
        ):
            continue
        seen.add(value)
        amounts.append((value, match))
    # A range whose endpoint is a money amount is two amounts: "3-5 LPA" prints
    # both bounds even though only "5" sits next to the magnitude word.
    values = {value for value, _ in amounts}
    for match in _NUMBER.finditer(clean):
        separator = _RANGE_SEPARATOR.match(clean, match.end())
        if separator is None:
            continue
        other = _NUMBER.match(clean, separator.end())
        if other is None:
            continue
        endpoints = ((float(match.group(0)), match), (float(other.group(0)), other))
        if values.isdisjoint(value for value, _ in endpoints):
            continue
        for value, endpoint in endpoints:
            if value not in seen:
                seen.add(value)
                amounts.append((value, endpoint))
    return amounts


#: Conversion glues a short function word to the number word it precedes
#: (doc204: ``period \noffour years`` — "of" + "four" with no space, the
#: parenthetical lost to a truncated quote). The consumed prefix is
#: replaced by spaces — same length, so every offset into the original
#: span stays valid — and only a token that IS prefix+number-word matches:
#: a real word merely containing a number word ("weight", "intensity")
#: never does, a Devanagari/letter prefix never does either.
_GLUE_PREFIXES = ("from", "for", "the", "and", "are", "in", "to", "by", "of", "is", "an", "a")
_GLUE_NUMBER_WORD = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(_GLUE_PREFIXES)
    + r")(?P<word>"
    + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))
    + r")(?![A-Za-z])",
    re.I,
)


def _unglue_number_words(text: str) -> str:
    """Blank glued function-word prefixes before a number word, in place.

    ``offour`` becomes ``  four``: derivation-only, length-preserving, so
    span offsets computed on the result are offsets into the original.
    """

    def _blank(match: re.Match[str]) -> str:
        return " " * (match.start("word") - match.start()) + match.group("word")

    return _GLUE_NUMBER_WORD.sub(_blank, text)


def _number_words_value(text: str) -> int | None:
    """Value of the English number words in ``text`` (``thirty`` -> 30)."""
    text = _unglue_number_words(text)
    total = 0
    current = 0
    found = False
    for match in _NUMBER_WORD.finditer(text):
        word = match.group(0).lower()
        if word == "hundred":
            current = (current or 1) * 100
        else:
            current += _NUMBER_WORDS[word]
        found = True
    return total + current if found else None


def _word_number_groups(text: str) -> list[tuple[int, int, int]]:
    """Consecutive number words as ``(start, end, value)`` groups.

    ``twenty one`` is one group (21) because only whitespace/hyphens join two
    words; ``two to three`` is two groups, which the caller must treat as
    ambiguous rather than summing into 5.
    """
    text = _unglue_number_words(text)
    groups: list[list[int]] = []
    for match in _NUMBER_WORD.finditer(text):
        if groups and re.fullmatch(r"[\s-]+", text[groups[-1][1] : match.start()]):
            groups[-1][1] = match.end()
        else:
            groups.append([match.start(), match.end()])
    values: list[tuple[int, int, int]] = []
    for start, end in groups:
        value = _number_words_value(text[start:end])
        if value is not None:
            values.append((start, end, value))
    return values


def _duration_derived(
    spec: FieldSpec,
    number: int,
    clean: str,
    *,
    span_text: str,
    number_words: str | None = None,
) -> DerivedValue:
    """Attach the span's printed duration unit and convert it to the field's.

    A span that prints no unit keeps the bare number (a table cell inherits its
    unit from the header), except for a word number, which is a pronoun far more
    often than a duration. A printed unit that disagrees with the field kind is
    a rejection unless it is an exact conversion in ``_DURATION_CONVERSIONS``:
    ``3 years`` for a months field is 36 months, never 3. The printed unit and
    the conversion are recorded on the qualifier so a converted value is never
    silently converted.
    """
    printed = _printed_duration_units(clean)
    if len(printed) > 1:
        return DerivedValue(
            None,
            reason="unparseable_unit",
            detail=(
                f"span {span_text!r} prints several duration units {sorted(printed)}; "
                "refusing to pick one"
            ),
        )
    kind = str(spec.unit_kind)
    printed_unit = next(iter(printed), None)
    if printed_unit is None:
        if number_words is not None:
            return DerivedValue(
                None,
                reason="unparseable_value",
                detail=(
                    f"span {span_text!r} prints the number words {number_words!r} "
                    "but no duration unit"
                ),
            )
        return DerivedValue(number, unit=kind, number_words=number_words)
    conversion: str | None = None
    value = number
    if printed_unit != kind:
        rule = _DURATION_CONVERSIONS.get((printed_unit, kind))
        if rule is None:
            return DerivedValue(
                None,
                reason="unparseable_unit",
                detail=(
                    f"span {span_text!r} prints {printed_unit!r} but the field requires "
                    f"{kind!r}; refusing to relabel it"
                ),
            )
        factor, conversion = rule
        value = number * factor
    return DerivedValue(
        value,
        unit=kind,
        printed_unit=printed_unit,
        unit_conversion=conversion,
        number_words=number_words,
    )


def _period_from_span(text: str) -> str | None:
    for period, pattern in _PERIOD_PATTERNS:
        if pattern.search(text):
            return period
    return None


def _parse_date(text: str) -> str | None:
    parsed = _parse_date_token(text)
    return parsed[0] if parsed is not None else None


#: Ordinal day suffix as notifications print it ("18th December 2026").
_ORDINAL_DAY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.I)


def _date_scan_text(text: str) -> str:
    """``text`` with ordinal suffixes and commas blanked, length preserved.

    Printed dates vary in punctuation ("18th December, 2026"), and strptime
    cannot read the ordinal. Blanking to spaces keeps every offset valid, so a
    pattern match still maps back to the verbatim printed token.
    """
    blanked = _ORDINAL_DAY.sub(
        lambda match: match.group(1) + " " * (len(match.group(0)) - len(match.group(1))),
        text,
    )
    return blanked.replace(",", " ")


def _strptime_printed_date(token: str, fmt: str):
    """``strptime`` over a printed token, slash-spacing normalised (v13)."""

    text = _date_scan_text(token)
    if "/" in fmt:
        text = re.sub(r"\s*/\s*", "/", text)
    return datetime.strptime(text, fmt)


def _parse_date_token(text: str) -> tuple[str, str] | None:
    """Parse a full printed date; return ``(ISO date, printed token)``."""

    scan = _date_scan_text(text)
    for fmt, pattern in _DATE_PATTERNS:
        match = pattern.search(scan)
        if match is None:
            continue
        token = text[match.start(1) : match.end(1)]
        try:
            return _strptime_printed_date(token, fmt).date().isoformat(), token
        except ValueError:
            continue
    for match in _HINDI_DATE.finditer(scan):
        iso = _hindi_date_iso(match)
        if iso is not None:
            return iso, text[match.start() : match.end()]
    return None


def _parse_all_date_tokens(text: str) -> list[tuple[str, str, int, int]]:
    """Every distinct full date printed in ``text``, in print order.

    Returns ``(ISO date, printed token, start, end)`` per token. Candidates
    from all patterns are collected, invalid calendar dates dropped, and
    overlapping matches (``%d %B %Y`` and ``%d %b %Y`` both match
    "12 March 2027") deduped by span, earliest pattern winning a tie.
    """

    scan = _date_scan_text(text)
    candidates: list[tuple[int, int, int, str, str]] = []
    for order, (fmt, pattern) in enumerate(_DATE_PATTERNS):
        for match in pattern.finditer(scan):
            token = text[match.start(1) : match.end(1)]
            try:
                iso = _strptime_printed_date(token, fmt).date().isoformat()
            except ValueError:
                continue
            candidates.append((match.start(1), order, match.end(1), iso, token))
    hindi_order = len(_DATE_PATTERNS)
    for match in _HINDI_DATE.finditer(scan):
        iso = _hindi_date_iso(match)
        if iso is None:
            continue
        candidates.append(
            (match.start(), hindi_order, match.end(), iso, text[match.start() : match.end()])
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    tokens: list[tuple[str, str, int, int]] = []
    occupied_end = -1
    for start, _order, end, iso, token in candidates:
        if start < occupied_end:
            continue
        tokens.append((iso, token, start, end))
        occupied_end = end
    return tokens


def _parse_all_month_tokens(text: str) -> list[tuple[str, str, int, int]]:
    """Every month-precision token in ``text``, in print order (see above)."""

    candidates: list[tuple[int, int, int, str, str]] = []
    for order, match in enumerate(_MONTH_YEAR.finditer(text)):
        month = _MONTH_NUMBERS.get(match.group(1)[:3].lower())
        if month is None:
            continue
        candidates.append(
            (match.start(), order, match.end(), f"{match.group(2)}-{month:02d}", match.group(0))
        )
    offset = len(candidates)
    for index, match in enumerate(_NUMERIC_MONTH_YEAR.finditer(text)):
        candidates.append(
            (
                match.start(),
                offset + index,
                match.end(),
                f"{match.group(2)}-{int(match.group(1)):02d}",
                match.group(0),
            )
        )
    hindi_offset = offset + len(candidates)
    for index, match in enumerate(_HINDI_MONTH_YEAR.finditer(text)):
        month = _HINDI_MONTHS.get(match.group(1))
        if month is None:
            continue
        candidates.append(
            (
                match.start(),
                hindi_offset + index,
                match.end(),
                f"{match.group(2)}-{month:02d}",
                match.group(0),
            )
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    tokens: list[tuple[str, str, int, int]] = []
    occupied_end = -1
    for start, _order, end, value, token in candidates:
        if start < occupied_end:
            continue
        tokens.append((value, token, start, end))
        occupied_end = end
    return tokens


#: Date predicates whose value is the FIRST date a span prints: a span like
#: "10.10.2026 to 18.10.2026" is a window, and its opening is its first date.
_DATE_FIRST_PREDICATES = frozenset({"exam.registration_opens", "exam_registration_opens"})
#: Date predicates whose value is the LAST date a span prints: the closing
#: of the same window. Taking the first here published the OPENS date as the
#: registration close (claim 2346) — the verifier adjudicates quote vs
#: predicate and never sees the derived value, so nothing downstream caught it.
_DATE_LAST_PREDICATES = frozenset({"exam.registration_closes", "exam_registration_closes"})
#: Every other date predicate takes exactly one date ("exam.date" is one
#: sitting, "accreditation.valid_until" is one validity end). A multi-date
#: span for one of these is refused coded, never silently first-picked.
#: Unknown/new date predicates default to this single-date rule.
#: ``exam.sitting_dates`` is the one plural exception (derivation v13): it
#: takes EVERY date the span prints as an ISO list.
_DATE_SINGLE_PREDICATES = frozenset({"exam.date", "accreditation.valid_until"})
_SITTING_DATES_PREDICATES = frozenset({"exam.sitting_dates"})


def _pick_date_token(
    tokens: list[tuple[str, str, int, int]],
    predicate: str | None,
    *,
    span_text: str,
    kind: str,
) -> tuple[str, str] | DerivedValue:
    """Choose the one token a predicate may take, refusing ambiguity coded."""

    if predicate in _DATE_LAST_PREDICATES:
        chosen = tokens[-1]
        return chosen[0], chosen[1]
    if predicate in _DATE_FIRST_PREDICATES:
        chosen = tokens[0]
        return chosen[0], chosen[1]
    if len(tokens) == 1:
        return tokens[0][0], tokens[0][1]
    printed = ", ".join(token for _value, token, _start, _end in tokens)
    return DerivedValue(
        None,
        reason="unparseable_value",
        detail=(
            f"span {span_text!r} prints {len(tokens)} {kind} dates ({printed}) but "
            f"predicate {predicate!r} takes exactly one; refusing to pick one"
        ),
    )


def _parse_month_precision(text: str) -> tuple[str, str] | None:
    """Parse a month-only printed date; return ``(YYYY-MM, printed token)``.

    Runs only when no full-date pattern matched, so "12 March 2027" never
    degrades to month precision. The token must name a real month: "Session
    2026-27" is not a date and stays unparseable.
    """

    match = _MONTH_YEAR.search(text)
    if match is not None:
        month = _MONTH_NUMBERS.get(match.group(1)[:3].lower())
        if month is not None:
            return f"{match.group(2)}-{month:02d}", match.group(0)
    match = _NUMERIC_MONTH_YEAR.search(text)
    if match is not None:
        return f"{match.group(2)}-{int(match.group(1)):02d}", match.group(0)
    return None


def _printed_time(text: str) -> tuple[str, int, int] | None:
    """A printed clock time; return ``(printed token, hour, minute)`` or None."""

    match = _TIME_OF_DAY.search(text)
    if match is not None:
        hour = int(match.group(1))
        if not 1 <= hour <= 12:
            return None
        minute = int(match.group(2) or 0)
        suffix = match.group(3).lower()
        if suffix == "p" and hour != 12:
            hour += 12
        if suffix == "a" and hour == 12:
            hour = 0
        return match.group(0), hour, minute
    match = _TIME_OF_DAY_24H.search(text)
    if match is not None:
        return match.group(0), int(match.group(1)), int(match.group(2))
    return None


def _date_derived_value(span_text: str, clean: str, predicate: str | None = None) -> DerivedValue:
    """The deterministic date parser: full date, or month precision, or reject.

    Predicate-aware (derivation v5): ``registration_opens`` predicates take
    the FIRST date in the span, ``registration_closes`` predicates the LAST,
    and every other date predicate (``exam.date``,
    ``accreditation.valid_until``, and any future date predicate) takes the
    date only when the span prints exactly one — a multi-date span refuses
    coded (``unparseable_value``) instead of silently picking one.

    A full date is ``precision: day`` and, when the span prints a time of day,
    the claim value is the equivalent UTC instant (IST has no DST, so a
    "5:00 pm on 12/03/2027" deadline stays on the printed day). A month-only
    span keeps its month as ``YYYY-MM`` with ``precision: month`` — never a
    fabricated day. ``date_text`` always carries the printed token verbatim.

    ``exam.sitting_dates`` (derivation v13) is plural: the value is the ISO
    list of every date the span prints (deduplicated, print order), never
    the raw prose sentence around them (claim 2619 shape); a span printing
    no parseable date refuses coded like every other date predicate.
    """

    if predicate in _SITTING_DATES_PREDICATES:
        for text in (span_text, clean):
            tokens = _parse_all_date_tokens(text)
            if tokens:
                values = list(dict.fromkeys(iso for iso, _token, _s, _e in tokens))
                printed = ", ".join(token for _iso, token, _s, _e in tokens)
                return DerivedValue(values, precision="day", date_text=printed)
        for text in (span_text, clean):
            tokens = _parse_all_month_tokens(text)
            if tokens:
                values = list(dict.fromkeys(value for value, _t, _s, _e in tokens))
                printed = ", ".join(token for _v, token, _s, _e in tokens)
                return DerivedValue(values, precision="month", date_text=printed)
        return DerivedValue(
            None,
            reason="unparseable_value",
            detail=f"span {span_text!r} is not a recognisable date",
        )
    for text in (span_text, clean):
        tokens = _parse_all_date_tokens(text)
        if not tokens:
            continue
        picked = _pick_date_token(tokens, predicate, span_text=span_text, kind="full")
        if isinstance(picked, DerivedValue):
            return picked
        iso_date, date_token = picked
        printed_time = _printed_time(text)
        if printed_time is not None:
            time_token, hour, minute = printed_time
            instant = datetime.combine(
                datetime.strptime(iso_date, "%Y-%m-%d").date(),
                time(hour, minute),
                tzinfo=_IST,
            ).astimezone(UTC)
            return DerivedValue(
                instant.isoformat(),
                precision="day",
                date_text=f"{date_token} {time_token}",
            )
        return DerivedValue(iso_date, precision="day", date_text=date_token)
    for text in (span_text, clean):
        tokens = _parse_all_month_tokens(text)
        if not tokens:
            continue
        picked = _pick_date_token(tokens, predicate, span_text=span_text, kind="month-precision")
        if isinstance(picked, DerivedValue):
            return picked
        value, token = picked
        return DerivedValue(value, precision="month", date_text=token)
    return DerivedValue(
        None,
        reason="unparseable_value",
        detail=f"span {span_text!r} is not a recognisable date",
    )


def _parse_boolean(text: str) -> bool | None:
    lowered = text.lower()
    negatives = (
        "not included",
        "not counted",
        "not considered",
        "excluded",
        "excludes",
        "does not",
        "false",
        r"\bno\b",
        r"\bnot\b",
        r"\bnever\b",
    )
    positives = (
        "included",
        "counted",
        "considered",
        "yes",
        "true",
        "required",
        "mandatory",
        "requires",
    )
    for marker in negatives:
        if re.search(marker, lowered):
            return False
    for marker in positives:
        if re.search(marker, lowered):
            return True
    return None


@dataclass(frozen=True)
class DerivedValue:
    value: Any
    unit: str | None = None
    period: str | None = None
    reason: RejectionReason | None = None
    detail: str = ""
    #: Predicate of the sibling claim that supplied the period, when the span
    #: itself printed none. Review-console provenance, never a model guess.
    period_from: str | None = None
    #: Date precision the document actually printed: "day" (a full date) or
    #: "month" (a month-only span such as "March 2027"). Month precision is
    #: recorded, never completed into a fabricated day.
    precision: Literal["day", "month"] | None = None
    #: The printed date token verbatim, kept beside the normalised value so a
    #: deadline never loses its original printed form.
    date_text: str | None = None
    #: Where a money claim's currency came from: the span itself, the table
    #: column header, a page/section caption, the document-level sibling, or
    #: the ``LPA`` unit (which is INR by definition). Recorded on the qualifier
    #: whenever it is not printed in the span.
    currency_from: str | None = None
    #: The borrowed currency token verbatim and its document span, when the
    #: currency came from a token outside the claim span (``document`` /
    #: ``document_single_token`` / ``sibling:…``): the verifier must see the
    #: printed evidence the derivation borrowed, not judge span-local absence
    #: (derivation v11, doc301 claim 2610 shape).
    currency_token: str | None = None
    currency_token_start: int | None = None
    currency_token_end: int | None = None
    #: The period sibling's printed span verbatim + offsets, when the period
    #: came from the document-level sibling named by ``period_from``.
    period_token: str | None = None
    period_token_start: int | None = None
    period_token_end: int | None = None
    #: Multiplier applied to the printed number (``lakh`` -> 100000). Recorded
    #: on the qualifier so a scaled value is never silently scaled.
    magnitude: int | None = None
    #: The printed magnitude token (``lakh``, ``LPA``) beside the multiplier.
    magnitude_text: str | None = None
    #: The printed number words the value came from (``three`` in "three
    #: completed years"). Recorded on the qualifier: a value parsed from prose
    #: keeps the prose it was parsed from.
    number_words: str | None = None
    #: The duration unit the span itself printed ("years", "months"), beside
    #: the normalised unit. A converted value is never silently relabelled.
    printed_unit: str | None = None
    #: The deterministic conversion applied to the printed value
    #: (``years*12=months``), recorded on the qualifier whenever it is not
    #: identity.
    unit_conversion: str | None = None
    #: How a composite printed duration was read ("four years including one
    #: year of internship" -> total 48, internship component 12), recorded on
    #: the qualifier so the grammar choice is never silent.
    duration_basis: str | None = None
    #: The yes/no answer a text span states (``True`` yes, ``False`` no), when
    #: the field records polarity: a printed negative accreditation answer
    #: ("Does your institute have a valid NAAC Accreditation? NO") is a value,
    #: never UNKNOWN.
    polarity: bool | None = None


def _currencies_in(text: str | None) -> list[str]:
    """Every distinct currency code a printed fragment names, in print order."""
    if not text:
        return []
    clean, _ = canonicalise(text)
    codes: list[str] = []
    for match in _CURRENCY_CODE.finditer(clean):
        if match.group(1) not in codes:
            codes.append(match.group(1))
    return codes


def _currency_in(text: str | None) -> str | None:
    """The currency code a printed fragment names, after canonicalisation."""
    codes = _currencies_in(text)
    return codes[0] if codes else None


def _currency_token_evidence(
    text: str, code: str, scope: tuple[int, int] | None = None
) -> tuple[str, int, int] | None:
    """The first printed token naming ``code``: verbatim text + document span.

    Canonicalisation maps ``₹``/``Rs.``/``rupees`` to the code; the mapping
    carries the match back to the verbatim substring of ``text``. With
    ``scope``, only a token fully inside it counts.
    """

    clean, mapping = canonicalise(text)
    for match in _CURRENCY_CODE.finditer(clean):
        if match.group(1) != code:
            continue
        start = mapping[match.start()][0]
        end = mapping[match.end() - 1][1]
        if scope is not None and not (scope[0] <= start and end <= scope[1]):
            continue
        return text[start:end], start, end
    return None


#: A salary caption that declares its money in lakhs per annum: "Median salary
#: offered (LPA)", "Package (in lakhs per annum)". The magnitude and the period
#: are part of the declaration, not a default: a bare number under this header
#: is 100000x its printed digits and yearly.
_CAPTION_LPA = re.compile(
    r"\b(?:salary|salaries|package|pay|stipend|ctc|amounts?|figures?|values?)\b"
    r"[^\n]{0,80}?\(?\s*(?P<token>LPA|lakhs?\s+per\s+annum|lacs?\s+per\s+annum)\s*\)?",
    re.I,
)


@dataclass(frozen=True)
class _MoneyCaption:
    """What a page/section caption declares about the money printed below it."""

    currency: str | None = None
    magnitude: int | None = None
    magnitude_text: str | None = None
    period: str | None = None


def _caption_money(window: str) -> _MoneyCaption | None:
    """The money declaration of a page/section caption, when exactly one shape.

    Two different caption currencies cancel out: borrowing either would be a
    guess. An LPA caption is INR lakhs per annum, but when the same window also
    prints an explicit currency caption the two declarations cannot be told
    apart per table, so the magnitude is refused rather than guessed.
    """
    codes = {_currency_code(match.group("token")) for match in _CAPTION_CURRENCY.finditer(window)}
    codes |= {
        _currency_code(match.group("token")) for match in _CAPTION_CURRENCY_HI.finditer(window)
    }
    if len(codes) > 1:
        return None
    lpa = _CAPTION_LPA.search(window)
    if lpa is not None:
        if codes:
            # The page declares both an explicit currency caption and LPA:
            # which table each belongs to is unknown, so the magnitude is a
            # guess. Refuse it; the span's own unit (if any) still applies.
            return None
        return _MoneyCaption(
            currency="INR",
            magnitude=100_000,
            magnitude_text=lpa.group("token"),
            period="per_year",
        )
    if not codes:
        return None
    return _MoneyCaption(currency=next(iter(codes)))


def _money_derived(
    spec: FieldSpec,
    clean: str,
    *,
    span_text: str,
    column_header: str | None,
    caption: _MoneyCaption | None,
    default_currency: str | None,
    default_currency_from: str | None,
    cell_currency: str | None = None,
    row_text: str | None = None,
    default_currency_token: tuple[str, int, int] | None = None,
) -> DerivedValue:
    """Parse a money span: currency, one unambiguous amount, magnitude, period."""
    currency_match = _CURRENCY_CODE.search(clean)
    if currency_match is not None:
        currency, currency_from = currency_match.group(1), "span"
    elif cell_currency is not None:
        # The row's value cell prints the currency while the quote (a sub-span
        # or a bare number) does not: the cell is the printed declaration.
        currency, currency_from = cell_currency, "value_cell"
    elif row_text is not None and len(_currencies_in(row_text)) == 1:
        # The resolved row prints exactly one currency while the parsed value
        # cell does not: the row is still the printed declaration ("rupees
        # thirty thousand per annum ..."). Two currencies in one row are
        # ambiguous and never borrowed.
        currency, currency_from = _currencies_in(row_text)[0], "row"
    else:
        currency, currency_from = _borrow_currency(
            column_header=column_header,
            caption_currency=caption.currency if caption is not None else None,
            default_currency=default_currency,
            default_currency_from=default_currency_from,
        )
    # The borrowed token's evidence travels only when the default actually
    # supplied the currency (a nearer header/caption/span declaration wins
    # and carries its own evidence shape).
    borrowed_token: tuple[str, int, int] | None = None
    if (
        currency is not None
        and default_currency_token is not None
        and default_currency_from is not None
        and currency_from == default_currency_from
    ):
        borrowed_token = default_currency_token
    # LPA may be printed in the span itself, in the table's column header, or in
    # a page caption ("Median salary offered (LPA)"). All three are printed
    # declarations of INR lakhs per annum; none is a default.
    span_lpa = _LPA.search(clean)
    header_lpa = _LPA.search(column_header or "")
    caption_lpa = caption.magnitude_text if caption is not None and caption.magnitude else None
    lpa_text: str | None = None
    if span_lpa is not None:
        lpa_text = span_lpa.group(0)
    elif header_lpa is not None:
        lpa_text = header_lpa.group(0)
    elif caption_lpa is not None:
        lpa_text = caption_lpa
    amounts = _money_amounts(clean, magnitude_context=lpa_text is not None)
    if len(amounts) > 1:
        printed = ", ".join(f"{value:g}" for value, _ in amounts)
        return DerivedValue(
            None,
            reason="ambiguous_money",
            detail=(
                f"money span {span_text!r} prints {len(amounts)} distinct amounts "
                f"({printed}); refusing to take the first"
            ),
        )
    magnitudes = list(_MAGNITUDE.finditer(clean))
    if lpa_text is not None:
        # LPA is lakhs per annum: an INR magnitude and a per-year period. It is
        # handled before period words so the "PA" inside "LPA" is never read as
        # "per annum" on a bare 6.
        if currency is not None and currency != "INR":
            return DerivedValue(
                None,
                reason="unparseable_unit",
                detail=f"LPA is lakhs per annum in INR; span prints {currency}",
            )
        if not amounts:
            return DerivedValue(
                None,
                reason="unparseable_value",
                detail=f"LPA span {span_text!r} has no parseable number",
            )
        number, _ = amounts[0]
        return DerivedValue(
            _as_claim_value(number * 100_000),
            unit="INR",
            period="per_year",
            currency_from="lpa" if currency is None else currency_from,
            currency_token=borrowed_token[0] if borrowed_token else None,
            currency_token_start=borrowed_token[1] if borrowed_token else None,
            currency_token_end=borrowed_token[2] if borrowed_token else None,
            magnitude=100_000,
            magnitude_text=lpa_text,
        )
    if currency is None:
        return DerivedValue(
            None,
            reason="unparseable_unit",
            detail="money span prints no currency; a currency cannot be inferred",
        )
    if len(magnitudes) > 1:
        return DerivedValue(
            None,
            reason="unparseable_value",
            detail="span prints more than one magnitude word; refusing to guess how they combine",
        )
    magnitude: int | None = None
    magnitude_text: str | None = None
    if amounts:
        number, number_match = amounts[0]
        if magnitudes:
            magnitude_match = magnitudes[0]
            if not clean[number_match.end() : magnitude_match.start()].strip():
                magnitude = _MAGNITUDE_FACTORS[magnitude_match.group(0).lower()]
                magnitude_text = magnitude_match.group(0)
                number *= magnitude
    elif magnitudes:
        # No digits: "thirty thousand", "one lac" are parsed from words only
        # when a magnitude word is printed, so a stray "one" is never a value.
        magnitude_match = magnitudes[0]
        words = _number_words_value(clean[: magnitude_match.start()])
        if words is None:
            return DerivedValue(
                None,
                reason="unparseable_value",
                detail=f"money span {span_text!r} has a magnitude word but no number",
            )
        magnitude = _MAGNITUDE_FACTORS[magnitude_match.group(0).lower()]
        magnitude_text = magnitude_match.group(0)
        number = float(words * magnitude)
    else:
        return DerivedValue(
            None,
            reason="unparseable_value",
            detail=f"money span {span_text!r} has no parseable number",
        )
    period = _period_from_span(clean)
    if period is None and not spec.period_required:
        period = spec.period
    return DerivedValue(
        _as_claim_value(number),
        unit=currency,
        period=period,
        currency_from=currency_from,
        currency_token=borrowed_token[0] if borrowed_token else None,
        currency_token_start=borrowed_token[1] if borrowed_token else None,
        currency_token_end=borrowed_token[2] if borrowed_token else None,
        magnitude=magnitude,
        magnitude_text=magnitude_text,
    )


def _borrow_currency(
    *,
    column_header: str | None = None,
    caption_currency: str | None = None,
    default_currency: str | None = None,
    default_currency_from: str | None = None,
) -> tuple[str | None, str | None]:
    """The nearest printed currency when the span itself prints none."""
    header = _currency_in(column_header)
    if header is not None:
        return header, "column_header"
    if caption_currency is not None:
        return caption_currency, "caption"
    if default_currency is not None:
        return default_currency, default_currency_from or "sibling"
    return None, None


def _printed_duration_units(text: str) -> set[str]:
    """The duration units the span itself prints (``years``, ``months``, ...)."""
    return {name for name, pattern in _DURATION_UNITS if pattern.search(text)}


#: One printed number in a composite duration: digits, or the number words
#: the single-value parsers already speak (``twenty one`` included).
_NUMBER_WORD_TOKEN = "|".join(sorted({*_NUMBER_WORDS, "hundred"}, key=len, reverse=True))
_COMPOSITE_NUMBER = (
    rf"(?:\d+(?:\.\d+)?|(?:{_NUMBER_WORD_TOKEN})"
    rf"(?:[\s-]+(?:{_NUMBER_WORD_TOKEN})){{0,2}})"
)
_COMPOSITE_UNIT = r"(?:years?|yrs?|months?|mos?)"
_COMPOSITE_TAIL = r"(?P<tail>[^.;]{0,30})"
#: "4 years including one year of Internship": the first component is the
#: total; the second is a named component of it.
_COMPOSITE_INCLUDING = re.compile(
    rf"(?P<a>{_COMPOSITE_NUMBER})\s*(?P<au>{_COMPOSITE_UNIT})\b\s+including\s+"
    rf"(?P<b>{_COMPOSITE_NUMBER})\s*(?P<bu>{_COMPOSITE_UNIT})\b{_COMPOSITE_TAIL}",
    re.I,
)
#: "3 years & 6 months internship": the internship word right after the
#: second component marks THAT component as the internship.
_COMPOSITE_AMP = re.compile(
    rf"(?P<a>{_COMPOSITE_NUMBER})\s*(?P<au>{_COMPOSITE_UNIT})\b\s*(?:&|and)\s+"
    rf"(?P<b>{_COMPOSITE_NUMBER})\s*(?P<bu>{_COMPOSITE_UNIT})\b{_COMPOSITE_TAIL}",
    re.I,
)
#: "three years followed by compulsory 6 months rotatory internship"
#: (doc208 evasion shape): two components joined by "followed by", the
#: second labelled internship in its tail. Semantically the ``&`` shape:
#: the printed phrase does not say whether the first component already
#: includes the second, so a duration field refuses and an internship
#: field takes the labelled component.
_COMPOSITE_FOLLOWED_BY = re.compile(
    rf"(?P<a>{_COMPOSITE_NUMBER})\s*(?P<au>{_COMPOSITE_UNIT})\b\s+followed\s+by\b"
    rf"(?P<mid>[^.;]{{0,40}}?)(?P<b>{_COMPOSITE_NUMBER})\s*(?P<bu>{_COMPOSITE_UNIT})\b"
    rf"(?P<tail>[^.;]{{0,40}})",
    re.I,
)
#: "3 years 6 months" (optionally joined): the components sum to the total.
_COMPOSITE_SUM = re.compile(
    rf"(?P<a>{_COMPOSITE_NUMBER})\s*(?P<au>years?|yrs?)\b[\s,]*(?:&|and)?\s*"
    rf"(?P<b>{_COMPOSITE_NUMBER})\s*(?P<bu>months?|mos?)\b",
    re.I,
)
#: "four years (Eight Semesters)": the parenthetical restates the same total
#: in a second unit. The stated total is the value; the parenthetical is a
#: restatement, never a second component to add or pick between. Either
#: unit may be the printed total, but only a years/months total converts
#: deterministically (a semesters total has no conversion in the table).
_DURATION_UNIT_WORD = r"(?:years?|yrs?|months?|mos?|semesters?|weeks?|wks?|days?|hours?|hrs?)"
_COMPOSITE_PARENTHETICAL = re.compile(
    rf"(?P<a>{_COMPOSITE_NUMBER})\s*(?P<au>{_COMPOSITE_UNIT})\b[\s,]*"
    rf"\(\s*(?P<b>{_COMPOSITE_NUMBER})\s*(?P<bu>{_DURATION_UNIT_WORD})\b\s*\)",
    re.I,
)
#: "three and a half years" / "3 and a half years": X years plus half a year.
_COMPOSITE_HALF_AND_A = re.compile(
    rf"(?P<a>{_COMPOSITE_NUMBER})\s+and\s+(?:a\s+)?half\s+(?:a\s+)?(?:years?|yrs?)\b",
    re.I,
)
#: "Three Years and Half Year" / "3 years and half a year": same total.
_COMPOSITE_HALF_YEARS_AND = re.compile(
    rf"(?P<a>{_COMPOSITE_NUMBER})\s*(?P<au>years?|yrs?)\b[\s,]*"
    rf"(?:&|and)\s+(?:a\s+)?half\s+(?:a\s+)?(?:years?|yrs?)\b",
    re.I,
)
#: "3.5 years": a printed decimal year count; converting is the recorded
#: ``years*12`` arithmetic, and ``finish`` refuses a non-whole month total.
_COMPOSITE_DECIMAL_YEARS = re.compile(
    r"(?P<a>\d+\.\d+)\s*(?P<au>years?|yrs?)\b",
    re.I,
)
#: "(a) half (a) year" alone: six months, no number word needed.
_COMPOSITE_BARE_HALF = re.compile(
    r"(?<![A-Za-z])(?:a\s+)?half\s+(?:a\s+)?(?:years?|yrs?)\b",
    re.I,
)


def _composite_number(text: str) -> tuple[float | None, bool]:
    """``(value, was_words)`` for one printed composite-duration number."""
    token = text.strip()
    if token[0].isdigit():
        try:
            return float(token), False
        except ValueError:
            return None, False
    value = _number_words_value(token)
    return (float(value) if value is not None else None), True


def _component_months(number: str, unit: str) -> tuple[float | None, bool]:
    value, was_words = _composite_number(number)
    if value is None:
        return None, was_words
    return (value * 12 if unit.lower().startswith(("y", "yr")) else value), was_words


def _composite_duration(spec: FieldSpec, clean: str, span_text: str) -> DerivedValue | None:
    """Parse a composite printed duration deterministically, or ``None``.

    Grammar (the measured phase-1 shapes, digits and number words alike):

    - ``X including Y internship`` — X is the total, Y the internship
      component printed inside it. A duration field takes X; an internship
      field takes Y when the phrase marks it as internship.
    - ``X & Y internship`` — Y is the internship component. An internship
      field takes Y. A duration field REFUSES: the printed shape does not
      say whether X already includes Y (``3 years & 6 months internship``
      is 36 months including the internship, or 42 in all) and a total
      picked either way would be a guess.
    - ``X followed by … Y … internship`` — the ``&`` semantics in words
      (doc208): an internship field takes Y, a duration field REFUSES for
      the same reason.
    - ``X years Y months`` — the components sum to the total.
    - ``X years (Y semesters)`` — the parenthetical restates the total in a
      second unit; X is the total and the parenthetical is ignored for
      this field (a semesters field quoting the parenthetical alone still
      parses it as its own count, on its own field).
    - Half-year forms — ``three and a half years``, ``Three Years and
      Half Year``, ``3.5 years``, bare ``half a year`` — are X*12+6 (or 6)
      months. Digits and number words alike.

    The parenthetical and half-year shapes print a TOTAL with no named
    internship component, so an internship field refuses them exactly as
    it refuses the summed shape. The claim keeps the full printed phrase
    as its quote; the basis chosen
    is recorded on the qualifier. Shapes outside this grammar return
    ``None`` and fall through to the single-value parsers (which refuse
    multi-unit spans rather than guess).
    """
    kind = str(spec.unit_kind)
    is_internship = "internship" in spec.predicate

    def finish(
        months: float,
        *,
        basis: str,
        number_words: str | None,
        refusal: str | None = None,
    ) -> DerivedValue:
        if refusal is not None:
            return DerivedValue(None, reason="unparseable_value", detail=refusal)
        if months != int(months):
            return DerivedValue(
                None,
                reason="unparseable_value",
                detail=f"composite duration {span_text!r} is not a whole number of months",
            )
        total = int(months)
        if kind == "years":
            if total % 12:
                return DerivedValue(
                    None,
                    reason="unparseable_value",
                    detail=(
                        f"composite duration {span_text!r} is {total} months, not a "
                        "whole number of years"
                    ),
                )
            value: int = total // 12
        else:
            value = total
        return DerivedValue(
            value,
            unit=kind,
            number_words=number_words,
            unit_conversion="composite",
            duration_basis=basis,
        )

    including = _COMPOSITE_INCLUDING.search(clean)
    if including is not None:
        total_months, total_words = _component_months(including.group("a"), including.group("au"))
        part_months, part_words = _component_months(including.group("b"), including.group("bu"))
        if total_months is None or part_months is None:
            return None
        marked = re.search(r"\binternship\b", including.group("tail"), re.I) is not None
        if is_internship:
            if not marked:
                return finish(
                    0,
                    basis="",
                    number_words=None,
                    refusal=(
                        f"span {span_text!r} prints an 'including' component but never "
                        "marks it as an internship; refusing to call it one"
                    ),
                )
            return finish(
                part_months,
                basis=(
                    "composite_including_internship: the printed internship component "
                    "inside the stated total"
                ),
                number_words=including.group("b") if part_words else None,
            )
        return finish(
            total_months,
            basis=(
                "composite_including: the stated total, which the printed phrase "
                "says includes its internship component"
                if marked
                else "composite_including: the stated total"
            ),
            number_words=including.group("a") if total_words else None,
        )
    followed_by = _COMPOSITE_FOLLOWED_BY.search(clean)
    if followed_by is not None and re.search(
        r"\binternship\b", followed_by.group("mid") + followed_by.group("tail"), re.I
    ):
        part_months, part_words = _component_months(followed_by.group("b"), followed_by.group("bu"))
        if part_months is None:
            return None
        if is_internship:
            return finish(
                part_months,
                basis=(
                    "composite_followed_by_internship: the component the printed "
                    "phrase itself labels internship"
                ),
                number_words=followed_by.group("b") if part_words else None,
            )
        return finish(
            0,
            basis="",
            number_words=None,
            refusal=(
                f"span {span_text!r} prints a total and a 'followed by … internship' "
                "component without saying whether the total already includes it; "
                "refusing to guess the programme duration (the internship "
                "component itself still captures on its own field)"
            ),
        )
    amp = _COMPOSITE_AMP.search(clean)
    if amp is not None and re.search(r"\binternship\b", amp.group("tail"), re.I):
        part_months, part_words = _component_months(amp.group("b"), amp.group("bu"))
        if part_months is None:
            return None
        if is_internship:
            return finish(
                part_months,
                basis=(
                    "composite_ampersand_internship: the component the printed "
                    "phrase itself labels internship"
                ),
                number_words=amp.group("b") if part_words else None,
            )
        return finish(
            0,
            basis="",
            number_words=None,
            refusal=(
                f"span {span_text!r} prints a total and an '& ... internship' "
                "component without saying whether the total already includes it; "
                "refusing to guess the programme duration (the internship "
                "component itself still captures on its own field)"
            ),
        )
    parenthetical = _COMPOSITE_PARENTHETICAL.search(clean)
    if parenthetical is not None:
        total_months, total_words = _component_months(
            parenthetical.group("a"), parenthetical.group("au")
        )
        if total_months is None:
            return None
        if is_internship:
            return finish(
                0,
                basis="",
                number_words=None,
                refusal=(
                    f"span {span_text!r} prints a stated total restated in a "
                    "parenthetical with no internship component; refusing to "
                    "invent one"
                ),
            )
        return finish(
            total_months,
            basis=(
                "composite_parenthetical: the stated total; the parenthetical "
                "restatement in a second unit is ignored for this field"
            ),
            number_words=parenthetical.group("a") if total_words else None,
        )
    # Half-year total shapes: "N and a half years", "N years and half a
    # year", "N.N years", bare "half a year" — all X*12+6 (or 6) months.
    half_total: tuple[float, str | None] | None = None
    half_and_a = _COMPOSITE_HALF_AND_A.search(clean)
    half_years_and = _COMPOSITE_HALF_YEARS_AND.search(clean) if half_and_a is None else None
    decimal_years = (
        _COMPOSITE_DECIMAL_YEARS.search(clean)
        if half_and_a is None and half_years_and is None
        else None
    )
    if half_and_a is not None:
        years_value, years_words = _composite_number(half_and_a.group("a"))
        if years_value is None:
            return None
        half_total = (
            years_value * 12 + 6,
            half_and_a.group("a") if years_words else None,
        )
    elif half_years_and is not None:
        years_months, years_words = _component_months(
            half_years_and.group("a"), half_years_and.group("au")
        )
        if years_months is None:
            return None
        half_total = (
            years_months + 6,
            half_years_and.group("a") if years_words else None,
        )
    elif decimal_years is not None:
        years_months, _decimal_words = _component_months(
            decimal_years.group("a"), decimal_years.group("au")
        )
        if years_months is None:
            return None
        half_total = (years_months, None)
    else:
        bare_half = _COMPOSITE_BARE_HALF.search(clean)
        if bare_half is not None:
            half_total = (6.0, None)
    if half_total is not None:
        if is_internship:
            return finish(
                0,
                basis="",
                number_words=None,
                refusal=(
                    f"span {span_text!r} prints a total duration (half-year "
                    "form) with no internship component; refusing to invent one"
                ),
            )
        return finish(
            half_total[0],
            basis="composite_half_year: the stated years plus the printed half year",
            number_words=half_total[1],
        )
    summed = _COMPOSITE_SUM.search(clean)
    if summed is not None:
        years_months, _years_words = _component_months(summed.group("a"), summed.group("au"))
        months_part, _months_words = _component_months(summed.group("b"), summed.group("bu"))
        if years_months is None or months_part is None:
            return None
        if is_internship:
            return finish(
                0,
                basis="",
                number_words=None,
                refusal=(
                    f"span {span_text!r} prints a summed duration with no internship "
                    "component; refusing to invent one"
                ),
            )
        words = " ".join(
            part for part in (summed.group("a"), summed.group("b")) if not part[0].isdigit()
        )
        return finish(
            years_months + months_part,
            basis="composite_sum: years and months components sum to the total",
            number_words=words or None,
        )
    return None


def _derive(
    spec: FieldSpec,
    span_text: str,
    *,
    default_currency: str | None = None,
    default_currency_from: str | None = None,
    column_header: str | None = None,
    caption: _MoneyCaption | None = None,
    cell_currency: str | None = None,
    row_text: str | None = None,
    default_currency_token: tuple[str, int, int] | None = None,
) -> DerivedValue:
    """Derive ``value``/``unit`` from the resolved span with a typed parser."""
    kind = spec.unit_kind
    clean, _ = canonicalise(span_text)
    if kind == "money":
        return _money_derived(
            spec,
            clean,
            span_text=span_text,
            column_header=column_header,
            caption=caption,
            default_currency=default_currency,
            default_currency_from=default_currency_from,
            cell_currency=cell_currency,
            row_text=row_text,
            default_currency_token=default_currency_token,
        )
    if kind in {"count", "hours", "months", "years"}:
        if kind in {"months", "years"}:
            # A composite printed duration ("4 years including one year of
            # internship", "3 years 6 months") is read by its own grammar
            # before the single-number parsers, which would otherwise refuse
            # the several units it legitimately prints.
            composite = _composite_duration(spec, clean, span_text)
            if composite is not None:
                return composite
        digit = _NUMBER.search(clean)
        if digit is not None:
            number = float(digit.group(0))
            if _MAGNITUDE.search(clean):
                return DerivedValue(
                    None,
                    reason="unparseable_value",
                    detail="magnitude words are not auto-scaled; quote the printed figure",
                )
            if not float(number).is_integer():
                return DerivedValue(
                    None,
                    reason="unparseable_value",
                    detail=f"span {span_text!r} is not a whole count",
                )
            if kind == "count":
                return DerivedValue(int(number), unit=str(kind))
            return _duration_derived(spec, int(number), clean, span_text=span_text)
        groups = _word_number_groups(clean)
        if len(groups) > 1:
            printed_words = ", ".join(clean[start:end] for start, end, _ in groups)
            return DerivedValue(
                None,
                reason="unparseable_value",
                detail=(
                    f"span {span_text!r} prints more than one number word group "
                    f"({printed_words}); refusing to guess how they combine"
                ),
            )
        if not groups:
            return DerivedValue(
                None,
                reason="unparseable_value",
                detail=f"span {span_text!r} has no parseable integer",
            )
        start, end, value = groups[0]
        words = clean[start:end]
        if kind == "count":
            if clean[end:].lstrip().lower().startswith("of "):
                return DerivedValue(
                    None,
                    reason="unparseable_value",
                    detail=f"span {span_text!r} uses {words!r} as a pronoun, not a count",
                )
            return DerivedValue(value, unit=str(kind), number_words=words)
        return _duration_derived(spec, value, clean, span_text=span_text, number_words=words)
    if kind == "percent":
        ratio = _PERCENT_RATIO.search(clean)
        if ratio is not None:
            numerator = float(ratio.group(1))
            denominator = float(ratio.group(2))
            if denominator <= 0:
                return DerivedValue(
                    None, reason="unparseable_value", detail="rate has a zero denominator"
                )
            return DerivedValue(_as_claim_value(numerator / denominator), unit="ratio")
        if not _PERCENT_MARK.search(clean) and not _PERCENT_MARK.search(column_header or ""):
            return DerivedValue(
                None,
                reason="unparseable_value",
                detail="rate span prints no percent sign or x/y ratio",
            )
        number = _first_number(clean)
        if number is None:
            return DerivedValue(
                None, reason="unparseable_value", detail="rate span has no parseable number"
            )
        return DerivedValue(_as_claim_value(number / 100), unit="ratio")
    if kind == "date":
        return _date_derived_value(span_text, clean, predicate=spec.predicate)
    if kind == "boolean":
        parsed_bool = _parse_boolean(span_text)
        if parsed_bool is None:
            return DerivedValue(
                None,
                reason="unparseable_value",
                detail=f"span {span_text!r} does not state yes/no",
            )
        return DerivedValue(parsed_bool)
    if kind == "grade":
        matches = list(GRADE_TOKEN.finditer(clean))
        if not matches:
            return DerivedValue(
                None, reason="unparseable_value", detail=f"span {span_text!r} has no grade"
            )
        # A plus-bearing token is never the article "a": prefer it over a bare
        # letter when the quote contains both ("a grade of A+").
        match = next((item for item in matches if "+" in item.group("grade")), matches[0])
        # Keep the whole token (``A++`` is not ``A``); normalise case and
        # printed spacing only, exactly like the scoring transform will.
        grade = re.sub(r"\s+", "", match.group("grade")).upper()
        return DerivedValue(grade, unit="grade")
    if kind == "currency":
        codes = _currencies_in(span_text)
        if len(codes) != 1:
            detail = (
                f"span {span_text!r} prints no currency"
                if not codes
                else f"span {span_text!r} prints more than one currency ({', '.join(codes)})"
            )
            return DerivedValue(None, reason="unparseable_unit", detail=detail)
        return DerivedValue(codes[0], unit="currency")
    # text and untyped fields: the quote is the value, optionally narrowed.
    value = span_text.strip()
    if spec.value_pattern:
        match = re.search(spec.value_pattern, value, re.I | re.S)
        if match is not None:
            value = (match.group(1) if match.groups() else match.group(0)).strip()
    value = value.rstrip(".")
    if not value:
        return DerivedValue(
            None, reason="unparseable_value", detail="text span is empty after narrowing"
        )
    if spec.predicate == "exam.cycle_year":
        # Derivation v15: a single-year span derives the typed int year
        # (span/provenance untouched); range forms keep the printed string.
        typed_year = _cycle_year_typed_value(value)
        if typed_year is not None:
            return DerivedValue(typed_year)
    polarity = _parse_boolean(span_text) if spec.records_polarity else None
    return DerivedValue(value, polarity=polarity)


# --------------------------------------------------------------------------- validation


@dataclass
class _ResolvedField:
    name: str
    spec: FieldSpec
    extracted: ExtractedField
    resolution: SpanResolution
    confidence: float
    derived: DerivedValue | None = None
    rejection: Rejection | None = None
    #: The institution the resolved table row belongs to (multi-college matrices).
    institution: InstitutionIdentity | None = None
    #: Source predicate when the registry marked the quote as another
    #: predicate's scope: the claim is re-attributed, with the source recorded,
    #: never silently dropped.
    rerouted_from: str | None = None
    #: What the span was derived from when the model supplied no quote of its
    #: own: ``inline_amount`` (the currency printed beside an amount).
    derived_from: str | None = None

    @property
    def quote(self) -> str | None:
        return self.resolution.match.quote if self.resolution.match else None


_NUMERIC_UNIT_KINDS = frozenset({"count", "percent", "hours", "months", "years"})
#: Kinds whose span is attributed to a table row (value cell + column header).
#: Money is included for the header-safety gate, but its value is still parsed
#: from the whole quote: a money cell is often printed without its currency,
#: which lives in the column header.
_ROW_SCOPED_UNIT_KINDS = _NUMERIC_UNIT_KINDS | {"money"}


def _value_span_text(entry: _ResolvedField) -> str:
    """The span the value is parsed from.

    A row-scoped quote legitimately contains the row label ("3. B.Sc. ... 20"),
    and the first number in that string is the serial number, not the intake.
    When the resolver identified the row's numeric cell, the value is parsed
    from **that cell**, never from the first digit in the quote.
    """
    match = entry.resolution.match
    if match is None:
        return ""
    row = entry.resolution.row
    if row is not None and row.value_cell and entry.spec.unit_kind in _NUMERIC_UNIT_KINDS:
        return row.value_cell
    return match.quote


def _following_composite_end(text: str, end: int) -> int | None:
    """Sentence end when a composite trigger immediately follows ``end``.

    The doc208 evasion: the model quotes the sub-span ``three years`` from
    ``three years followed by compulsory 6 months rotatory internship`` and
    single-value parsing auto-supports 36, bypassing the pinned composite
    semantics its own sentence states. When the text right after the span —
    before the sentence ends at the next ``.``/``;`` — opens with a composite
    trigger (``including <component>``, ``& <component> … internship``,
    ``followed by <component> … internship``), the caller derives from the
    sentence-extended span, so ``_composite_duration`` decides. An internship
    phrase in a LATER sentence never fires: the extension stops at the
    sentence terminator, and a trigger there is a new statement, not this
    span's continuation.
    """
    terminator = re.search(r"[.;]", text[end:])
    sentence_end = end + terminator.start() if terminator is not None else len(text)
    rest = text[end:sentence_end]
    if not rest.strip():
        return None
    component = rf"{_COMPOSITE_NUMBER}\s*(?:years?|yrs?|months?|mos?)\b"
    if re.match(r"\s*including\s+", rest, re.I) and re.search(component, rest, re.I):
        return sentence_end
    if re.match(r"\s*(?:&|and)\s+", rest, re.I) and re.search(
        rf"{component}[^.;]*\binternship\b", rest, re.I
    ):
        return sentence_end
    if re.match(r"\s+followed\s+by\s+", rest, re.I) and re.search(
        rf"{component}[^.;]*\binternship\b", rest, re.I
    ):
        return sentence_end
    return None


def _caption_money_for(
    text: str,
    entry: _ResolvedField,
    page_bounds: Sequence[_PageBound],
    sections: _SectionBounds | None,
) -> _MoneyCaption | None:
    """The money declaration a same-page (or same-section) caption makes, if any.

    Captions are searched only inside the claim's own page, or its own section
    when no page geometry was supplied: a currency printed elsewhere in the
    document is never borrowed.
    """
    match = entry.resolution.match
    if match is None:
        return None
    located = _page_of_span(match.start, match.end, page_bounds)
    if located is not None:
        start, end = located[1]
        return _caption_money(text[start:end])
    if sections is not None:
        bound = _section_containing(match.start, match.end, sections)
        if bound is not None:
            return _caption_money(text[bound.start : bound.end])
    return None


#: Kinds whose value is occurrence-independent when every occurrence parses
#: alike: the span *is* the value. A currency is one code per document and a
#: text context is one phrase, so both qualify. Numbers never do - the same
#: digits mean different things in different rows/columns - so a numeric field
#: keeps rejecting even when its occurrences coincide. A field explicitly
#: flagged ``value_neutral`` also qualifies on its own declaration (the
#: exam cycle-year token: the same four digits at every occurrence are the
#: same year, and disagreeing occurrences still refuse).
_VALUE_NEUTRAL_KINDS = frozenset({"text", "currency"})


def _value_neutral_resolution(
    text: str,
    quote: str,
    spec: FieldSpec,
    *,
    pages: Sequence[Any] | None,
    sections: Sequence[Any] | None,
) -> SpanResolution | None:
    """Resolve an ambiguous text quote when its value cannot depend on location.

    Every occurrence is parsed; if they do not all produce the same value the
    field is value-uncertain and nothing is resolved. Otherwise one occurrence
    is chosen deterministically by scope: fewest occurrences per scope
    instance, then earliest occurrence. The claim records
    ``disambiguation: value_neutral`` plus the chosen scope, so the value is
    supported by every occurrence while the span stays one verbatim occurrence.
    """
    if spec.unit_kind not in _VALUE_NEUTRAL_KINDS and not spec.value_neutral:
        return None
    hits = _quote_occurrences(text, quote)
    if len(hits) < 2:
        return None
    values: list[Any] = []
    for start, end, _mode in hits:
        derived = _derive(spec, text[start:end])
        if derived.reason is not None or derived.value is None:
            return None
        values.append(derived.value)
    if any(value != values[0] for value in values[1:]):
        return None
    page_bounds = _normalise_pages(pages)
    section_bounds = _normalise_sections(sections)
    if not page_bounds and not section_bounds:
        return None
    best: tuple[tuple[int, int, int, int], int, _PageBound | None, _SectionBound | None] | None = (
        None
    )
    for index, (start, end, _mode) in enumerate(hits):
        page = _page_containing(start, end, page_bounds) if page_bounds else None
        section = _section_containing(start, end, section_bounds) if section_bounds else None
        if page is None and section is None:
            continue
        if page is not None:
            count = sum(1 for hit in hits if _page_containing(hit[0], hit[1], page_bounds) == page)
            key = (0, count, start)
        else:
            assert section is not None
            count = sum(
                1 for hit in hits if _section_containing(hit[0], hit[1], section_bounds) == section
            )
            key = (1, count, start)
        if best is None or key < best[0]:
            best = (key, index, page, section)
    if best is None:
        return None
    _key, index, page, section = best
    start, end, mode = hits[index]
    matched = text[start:end]
    return SpanResolution(
        "resolved",
        SpanMatch(
            start,
            end,
            matched,
            mode,  # type: ignore[arg-type]
            1.0 if mode == "exact" else _ratio(quote, matched),
        ),
        disambiguation="value_neutral",
        scope="page" if page is not None else "section",
        page_no=(
            page.page_no if page is not None else (section.page_no if section is not None else None)
        ),
        scope_span=(
            (page.start, page.end)
            if page is not None
            else ((section.start, section.end) if section is not None else None)
        ),
        scope_label=(section.heading_text if page is None and section is not None else None),
        scope_path=section.path if page is None and section is not None else None,
    )


def _date_value_neutral_resolution(
    text: str,
    quote: str,
    spec: FieldSpec,
    *,
    pages: Sequence[Any] | None,
    sections: Sequence[Any] | None,
) -> SpanResolution | None:
    """Resolve a repeated bare-date quote when every occurrence parses alike.

    A bare printed date ("18.10.2026") quoted for a registration close may
    occur twice in one notification (window line + summary line); the ladder
    calls it ambiguous, yet the value cannot depend on which occurrence is
    chosen when ALL of them parse (predicate-aware) to the same date. That
    is the doc29 shape. Occurrences that disagree — or any occurrence that
    does not parse — keep the ambiguous rejection. The chosen occurrence is
    predicate-aware: last for closes predicates, first otherwise, recorded
    as ``value_neutral`` like the text rung.
    """
    if spec.unit_kind != "date":
        return None
    hits = _quote_occurrences(text, quote)
    if len(hits) < 2:
        return None
    values: list[tuple[Any, Any]] = []
    for start, end, _mode in hits:
        derived = _date_derived_value(text[start:end], text[start:end], predicate=spec.predicate)
        if derived.reason is not None or derived.value is None:
            return None
        values.append((derived.value, derived.precision))
    if any(value != values[0] for value in values[1:]):
        return None
    index = len(hits) - 1 if spec.predicate in _DATE_LAST_PREDICATES else 0
    start, end, mode = hits[index]
    matched = text[start:end]
    page_bounds = _normalise_pages(pages)
    section_bounds = _normalise_sections(sections)
    page = _page_containing(start, end, page_bounds) if page_bounds else None
    section = _section_containing(start, end, section_bounds) if section_bounds else None
    return SpanResolution(
        "resolved",
        SpanMatch(
            start,
            end,
            matched,
            mode,  # type: ignore[arg-type]
            1.0 if mode == "exact" else _ratio(quote, matched),
        ),
        disambiguation="value_neutral",
        scope="page" if page is not None else ("section" if section is not None else "document"),
        page_no=(
            page.page_no if page is not None else (section.page_no if section is not None else None)
        ),
        scope_span=(
            (page.start, page.end)
            if page is not None
            else ((section.start, section.end) if section is not None else None)
        ),
        scope_label=(section.heading_text if page is None and section is not None else None),
        scope_path=section.path if page is None and section is not None else None,
    )


def _reroute_entries(entries: list[_ResolvedField], predicate_rules: Any | None) -> None:
    """Re-attribute a resolved quote to the predicate that owns its scope.

    ``FieldSpec.reroute_to`` names the owning predicate and the registry's
    ``reject_patterns`` for the source predicate are the measured wording that
    says the fact is out of scope (an institution accreditation quoted in a
    programme-recognition slot). The fact is not dropped: it moves to the field
    that owns it and the source predicate is recorded on the claim. When the
    owning field already resolved its own quote, the source claim is a
    duplicate and stays for the verifier's scope backstop, which rejects it
    with a stable reason.
    """
    if predicate_rules is None:
        return
    if not any(
        entry.rejection is None and entry.resolution.match is not None and entry.spec.reroute_to
        for entry in entries
    ):
        return
    if not hasattr(predicate_rules, "resolve"):
        # The registry arrives either resolved or as its config model; both
        # name the same rules, so the boundary accepts either and resolves here.
        from fmd.score.predicates import PredicateRegistry

        predicate_rules = PredicateRegistry.from_config(predicate_rules)
    resolved_predicates = {
        entry.spec.predicate
        for entry in entries
        if entry.rejection is None and entry.resolution.match is not None
    }
    for entry in entries:
        if entry.rejection is not None or entry.resolution.match is None:
            continue
        target = entry.spec.reroute_to
        if not target or target in resolved_predicates:
            continue
        rule = predicate_rules.resolve(entry.spec.predicate)
        if rule is None:
            continue
        patterns = tuple(str(pattern) for pattern in getattr(rule, "reject_patterns", ()) or ())
        if not any(re.search(pattern, entry.resolution.match.quote) for pattern in patterns):
            continue
        entry.rerouted_from = entry.spec.predicate
        entry.spec = replace(entry.spec, predicate=target, reroute_to=None)
        resolved_predicates.add(target)


def _reroute_grade_entries(entries: list[_ResolvedField]) -> None:
    """Re-attribute a bare grade resolved in a recognition slot to the grade predicate.

    ``FieldSpec.grade_reroute_to`` names the predicate that owns a NAAC grade.
    ``A``/``A+``/``B++`` is academic quality, not a recognition status: stored
    under ``institution_recognition_status`` it competed with UGC
    ``2(f)``/``12B`` wording for the same field and was invisible to the grade
    transform. The quote moves to the owning predicate and the source
    predicate is recorded on the claim (``rerouted_from``). Only a value that
    is *nothing but* a grade token is moved: a grade sentence ("Accredited by
    NAAC with an 'A' Grade") still states accreditation and stays a status.
    When the owning field already resolved its own quote, the source claim is
    a duplicate and stays for the verifier's scope backstop.
    """
    for entry in entries:
        target = entry.spec.grade_reroute_to
        if not target or entry.rejection is not None or entry.derived is None:
            continue
        grade = grade_token(entry.derived.value)
        if grade is None:
            continue
        if any(
            other is not entry
            and other.rejection is None
            and other.resolution.match is not None
            and other.spec.predicate == target
            for other in entries
        ):
            continue
        entry.rerouted_from = entry.spec.predicate
        entry.spec = replace(entry.spec, predicate=target, grade_reroute_to=None)
        entry.derived = replace(entry.derived, value=grade, unit="grade")


def _inline_amount_currency(
    fields: Sequence[tuple[str, FieldSpec, ExtractedField | None]],
) -> str | None:
    """The one currency printed inline by money quotes, as a span to resolve.

    A fee table often prints ``Rs.`` only beside the amounts, so the currency
    field has no standalone quote. When every money quote that prints a
    currency agrees on exactly one code, the first such quote is the verbatim
    span the currency field can resolve against; disagreeing codes are never
    guessed.
    """
    quotes: list[tuple[str, str]] = []
    for _name, spec, extracted in fields:
        if spec.unit_kind != "money" or extracted is None:
            continue
        quote = (extracted.quote or "").strip()
        if not quote:
            continue
        for code in _currencies_in(quote):
            quotes.append((code, quote))
    if len({code for code, _quote in quotes}) != 1:
        return None
    return quotes[0][1]


def _document_currency_span(
    text: str,
    fields: Sequence[tuple[str, FieldSpec, ExtractedField | None]],
    page_bounds: Sequence[_PageBound],
    section_bounds: _SectionBounds,
) -> str | None:
    """The line printing the document's one currency token, or ``None``.

    An annexure may print bare amounts throughout and name its currency
    exactly once, in a sentence of its own ("All amounts payable in Indian
    Rupees."). That printed token is recorded context for the money claims —
    never an inference: with no currency token anywhere in the document, or
    with two different currencies competing, this returns ``None`` and the
    bare amounts still refuse. When page/section geometry was supplied, the
    token must share a page or section with a quoted money amount: a caption
    currency on another page is never borrowed across pages.
    """
    if len(_currencies_in(text)) != 1:
        return None
    clean, mapping = canonicalise(text)
    match = _CURRENCY_CODE.search(clean)
    if match is None:
        return None
    start = mapping[match.start()][0]
    end = mapping[match.end() - 1][1]
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", start)
    if line_end == -1:
        line_end = len(text)
    line = text[line_start:line_end].strip()
    if not line:
        return None
    if not page_bounds and not len(section_bounds):
        return line
    token_page = _page_containing(start, end, page_bounds)
    token_section = _section_containing(start, end, section_bounds)
    for _name, spec, extracted in fields:
        if spec.unit_kind != "money" or extracted is None or not (extracted.quote or "").strip():
            continue
        quote = str(extracted.quote).strip()
        cursor = text.find(quote)
        while cursor != -1:
            span = (cursor, cursor + len(quote))
            if token_page is not None and _page_containing(*span, page_bounds) == token_page:
                return line
            if (
                token_section is not None
                and _section_containing(*span, section_bounds) == token_section
            ):
                return line
            cursor = text.find(quote, cursor + 1)
    return None


def _scoped_document_currency(
    text: str,
    entry: _ResolvedField,
    page_bounds: Sequence[_PageBound],
    section_bounds: _SectionBounds,
) -> tuple[str, str, tuple[str, int, int] | None] | None:
    """The one currency token printed in the money span's own scope.

    Returns ``(code, source, token_evidence)``: the verbatim token and its
    document span ride along so the claim's qualifier can carry the printed
    evidence the derivation borrowed (derivation v11).

    The scope is the span's page when page geometry was supplied, else its
    section, else the whole text; exactly one token there lends its code
    (source ``document``). When the scope yields NO token — the doc301
    annexure shape, amounts printed bare on a later page than the one
    token — and the whole document contains exactly one distinct
    normalised currency token, that token is borrowed document-wide
    (source ``document_single_token``, derivation v10, orchestrator-
    ratified semantics): one token in the document can only name those
    amounts. A document with two or more tokens, or none, never borrows.
    The same-page caption rule (``_caption_money_for``) is unchanged; this
    is the scoped-token fallback beneath it.
    """
    match = entry.resolution.match
    if match is None:
        return None
    page = _page_containing(match.start, match.end, page_bounds) if page_bounds else None
    section = (
        _section_containing(match.start, match.end, section_bounds) if len(section_bounds) else None
    )
    if page is not None:
        scope: tuple[int, int] | None = (page.start, page.end)
    elif section is not None:
        scope = (section.start, section.end)
    elif page_bounds or len(section_bounds):
        scope = None  # geometry supplied but span unlocated: no scope token
    else:
        scope = (0, len(text))
    codes = _currencies_in(text[scope[0] : scope[1]]) if scope is not None else []
    if len(codes) == 1:
        return codes[0], "document", _currency_token_evidence(text, codes[0], scope)
    if len(codes) > 1:
        return None
    # The scope printed no token. With no geometry the scope was the whole
    # text, so a document-wide borrow would be the same empty set.
    if scope == (0, len(text)):
        return None
    document_codes = _currencies_in(text)
    if len(document_codes) == 1:
        return (
            document_codes[0],
            "document_single_token",
            _currency_token_evidence(text, document_codes[0]),
        )
    return None


def validate_document(
    document: FamilyDocument,
    text: str,
    *,
    extraction_id: int,
    entity_id: int,
    bands: Bands | None = None,
    observed_at: datetime | None = None,
    fuzzy_threshold: float | None = None,
    default_confidence: float = 0.5,
    repair: bool = True,
    tables: list[Any] | None = None,
    pages: Sequence[Any] | None = None,
    sections: Sequence[Any] | None = None,
    section_source: str | None = None,
    predicate_rules: Any | None = None,
    window_pages: Sequence[Any] | None = None,
    window_sections: Sequence[Any] | None = None,
) -> ValidationResult:
    """Turn quote-first guided JSON into validated ``ClaimCreate`` rows.

    ``tables`` are the acquisition table objects for this document (``rows``,
    ``page``, ``cells``, ``column_header_uncertain``). They are used to
    turn an ambiguous quote plus its row ``context`` into one location, to
    refuse a value whose column header is uncertain, and to attribute a claim
    to the institution its table row belongs to: a multi-college matrix prints
    many institutions under one document entity, so the row's institution is
    recorded on the claim and a document-scoped aggregate whose row institution
    cannot be identified is refused rather than published as the document
    entity's.

    ``pages`` are the document's page spans (``PageSpan``-like) and ``sections``
    the section bounds (``SectionGeometry``-like). W8 prefers the outline tree
    bounds (each carries its level and a root→leaf ``path``); without a tree
    the flat W7 heuristic bounds are used unchanged. They power the W7 scope
    ladder — page and section uniqueness for a quote the model supplied no row
    context for — and the page number recorded on every resolved claim. They
    are never evidence. ``section_source`` names the extractor that produced
    the bounds (``outline`` | ``heuristic``) and is recorded beside the
    section-scope qualifier so a degraded run stays visible.

    ``fuzzy_threshold`` gates the fuzzy quote rung (brief §9): ``None`` means
    the default ``FUZZY_THRESHOLD`` (0.95). A fuzzy match publishes the
    matched document substring, never the model's near-miss string, so the
    published span still resolves exactly in ``text``.

    ``predicate_rules`` is the predicate registry (``config/predicates.yaml``
    resolved). It is consulted only to re-route a resolved quote that the
    registry marks as another predicate's scope; without it no re-attribution
    happens and the quote stays with the field the model chose.
    """
    fuzzy_threshold = FUZZY_THRESHOLD if fuzzy_threshold is None else fuzzy_threshold
    bands = bands or Bands.load()
    result = ValidationResult()
    page_bounds = _normalise_pages(pages)

    resolved: list[_ResolvedField] = []
    fields = list(document.fields())
    inline_currency = _inline_amount_currency(fields)
    document_currency = _document_currency_span(
        text, fields, page_bounds, _normalise_sections(sections)
    )
    for name, spec, extracted in fields:
        derived_from: str | None = None
        if extracted is None or not (extracted.quote or "").strip():
            derived_quote: str | None = None
            if (
                spec.unit_kind == "currency"
                and extracted is not None
                and extracted.abstain is not None
            ):
                if (
                    inline_currency is not None
                    and extracted.abstain.reason_code == "extraction_failed"
                ):
                    # The model read the currency but could not copy it as a
                    # standalone quote: the table prints it only beside the
                    # amounts. The amount's verbatim span carries it, so
                    # resolve there and derive the code instead of a gap.
                    derived_quote, derived_from = inline_currency, "inline_amount"
                elif document_currency is not None:
                    # No standalone-quote requirement: the document prints
                    # exactly one currency token (in a sentence of its own,
                    # away from the amounts). That printed line is recorded
                    # context — derived_from on the claim says so — and with
                    # no token anywhere this stays None and money refuses.
                    derived_quote, derived_from = document_currency, "document_inline_token"
            if derived_quote is not None:
                extracted = ExtractedField(quote=derived_quote)
            else:
                # Null is a value: "the document did not say". Emit nothing, reject nothing.
                result.outcomes.append(
                    FieldOutcome(
                        field=name,
                        predicate=spec.predicate,
                        outcome="abstained",
                        detail=(extracted.reason_if_null if extracted is not None else "") or "",
                        abstain=_abstain_payload(name, extracted),
                    )
                )
                continue
        if extracted.abstain is not None:
            # A quote is evidence and wins over metadata; the contradiction is
            # recorded rather than silently dropping either half.
            logger.warning(
                "%s: model returned both a quote and an abstain flag (%s); the quote is used",
                name,
                extracted.abstain.reason_code,
            )
        resolution = resolve_quote(
            text,
            str(extracted.quote),
            context=extracted.context,
            tables=tables,
            pages=pages,
            sections=sections,
            repair=repair,
            value_kind=spec.unit_kind,
            window_pages=window_pages,
            window_sections=window_sections,
            fuzzy_threshold=fuzzy_threshold,
        )
        confidence = (
            extracted.confidence if extracted.confidence is not None else default_confidence
        )
        confidence = max(0.0, min(1.0, confidence))
        entry = _ResolvedField(
            name=name,
            spec=spec,
            extracted=extracted,
            resolution=resolution,
            confidence=confidence,
            derived_from=derived_from,
        )
        if (
            resolution.status == "resolved"
            and resolution.match is not None
            and resolution.page_no is None
        ):
            # Row- and window-scoped spans get their page recorded here; the
            # unique/page/section paths already carry one from resolve_quote.
            located = _page_of_span(resolution.match.start, resolution.match.end, page_bounds)
            if located is not None and located[0] is not None:
                resolution = _with_scope(
                    resolution,
                    scope=resolution.scope or "row",
                    page_no=located[0],
                )
                entry.resolution = resolution
        if resolution.status == "ambiguous" and (
            not (extracted.context or "").strip()
            or resolution.context_unmatched
            or spec.value_neutral
        ):
            # Occurrence-independent text: every occurrence parses to the same
            # value, so the value does not depend on which one the ladder would
            # have picked. Record the choice instead of discarding the claim.
            neutral = _value_neutral_resolution(
                text,
                str(extracted.quote),
                spec,
                pages=pages,
                sections=sections,
            )
            if neutral is not None:
                resolution = neutral
                entry.resolution = resolution
        if resolution.status == "ambiguous" and spec.unit_kind == "date":
            # Repeated bare date: resolve only when every occurrence parses
            # (predicate-aware) to the same date; disagreement stays ambiguous.
            neutral_date = _date_value_neutral_resolution(
                text,
                str(extracted.quote),
                spec,
                pages=pages,
                sections=sections,
            )
            if neutral_date is not None:
                resolution = neutral_date
                entry.resolution = resolution
        if resolution.status == "ambiguous":
            entry.rejection = Rejection(
                field=name,
                predicate=spec.predicate,
                reason="ambiguous_span",
                detail=resolution.detail,
                quote=extracted.quote,
            )
        elif resolution.status == "unresolved":
            entry.rejection = Rejection(
                field=name,
                predicate=spec.predicate,
                reason="unresolved_span",
                detail=(resolution.detail or "quote does not resolve")
                + "; abstaining after one repair pass",
                quote=extracted.quote,
            )
        elif (
            tables
            and resolution.row is None
            and spec.unit_kind in _ROW_SCOPED_UNIT_KINDS
            and resolution.match is not None
        ):
            # A unique quote may still print a serial number before the value,
            # and its column may still be ambiguous. Attribute the row, if one
            # row holds this exact span.
            located = locate_row(
                text,
                str(extracted.quote),
                tables,
                (resolution.match.start, resolution.match.end),
            )
            if located is not None:
                identity, row_span, uncertain, header_span = located
                resolution = replace(
                    resolution,
                    row=identity,
                    row_span=row_span,
                    header_span=header_span,
                    column_uncertain=uncertain,
                )
                entry.resolution = resolution
        if (
            entry.rejection is None
            and resolution.column_uncertain
            and spec.unit_kind not in {"text", "date", "boolean", "grade"}
        ):
            # A resolving quote that points at the wrong column is worse than
            # null: the number would be attributed to a field it does not belong to.
            entry.rejection = Rejection(
                field=name,
                predicate=spec.predicate,
                reason="uncertain_column_header",
                detail=(
                    "the numeric cell's column header association is uncertain "
                    f"(acquisition flag); row context {resolution.context_quote!r} "
                    "is not a safe attribution"
                ),
                quote=resolution.match.quote if resolution.match else extracted.quote,
            )
        if entry.rejection is None and tables:
            institution = _institution_identity(text, tables, entry.resolution)
            if institution is not None:
                entry.institution = institution
        if (
            entry.rejection is None
            and spec.aggregate
            and tables
            and entry.institution is None
            and _document_is_multi_institution(tables)
        ):
            # A document-scoped total resolved inside a matrix of many
            # institutions cannot be attached to the document's entity: that is
            # the wrong institution for every row but one. Refuse it instead.
            entry.rejection = Rejection(
                field=name,
                predicate=spec.predicate,
                reason="institution_ambiguous",
                detail=(
                    "the aggregate resolved inside a multi-institution table but the "
                    "row's institution cannot be identified; refusing it rather than "
                    "attributing it to the document entity"
                ),
                quote=resolution.match.quote if resolution.match else extracted.quote,
            )
        if entry.rejection is None:
            guard = _quote_guard(entry, text)
            if guard is not None:
                guard_name, detail, guard_evidence = guard
                entry.rejection = Rejection(
                    field=name,
                    predicate=spec.predicate,
                    reason="guard_violation",
                    detail=detail,
                    quote=entry.resolution.match.quote
                    if entry.resolution.match is not None
                    else extracted.quote,
                    guard=guard_name,
                    guard_evidence=guard_evidence,
                )
                logger.warning("guard %s rejected %s: %s", guard_name, name, detail)
        resolved.append(entry)
        if (
            entry.rejection is None
            and resolution.match is not None
            and resolution.match.mode != "exact"
        ):
            result.rewrites.append(
                SpanRewrite(
                    field=name,
                    predicate=spec.predicate,
                    original_quote=str(extracted.quote),
                    corrected_quote=resolution.match.quote,
                    before_start=None,
                    before_end=None,
                    after_start=resolution.match.start,
                    after_end=resolution.match.end,
                    ratio=resolution.match.ratio,
                )
            )

    _reroute_entries(resolved, predicate_rules)
    sibling_currency = _context_currency(resolved)
    default_currency = sibling_currency[0] if sibling_currency else None
    default_currency_from = sibling_currency[1] if sibling_currency else None
    default_currency_token = sibling_currency[2] if sibling_currency else None
    caption_sections = _normalise_sections(sections) if sections else None
    for entry in resolved:
        if entry.rejection is not None or entry.resolution.match is None:
            continue
        caption = (
            _caption_money_for(text, entry, page_bounds, caption_sections)
            if entry.spec.unit_kind == "money"
            else None
        )
        entry_default_currency = default_currency
        entry_currency_from = default_currency_from
        entry_currency_token = default_currency_token
        if entry_default_currency is None and entry.spec.unit_kind == "money":
            # Last resort, still printed evidence: the one currency token in
            # this span's own page/section scope (an annexure sentence away
            # from the bare amounts), recorded as ``document``; when the
            # scope prints none, the document's single distinct token is
            # borrowed document-wide (``document_single_token``, v10).
            scoped = _scoped_document_currency(
                text,
                entry,
                page_bounds,
                caption_sections or _SectionBounds((), ()),
            )
            if scoped is not None:
                entry_default_currency, entry_currency_from, entry_currency_token = scoped
        span_text = _value_span_text(entry)
        if (
            entry.spec.unit_kind in {"months", "years"}
            and entry.resolution.match is not None
            and span_text == entry.resolution.match.quote
        ):
            # Composite-evasion guard (derivation v10, doc208): a sub-span
            # quote whose own sentence continues into an internship
            # component derives from the sentence-extended span through the
            # composite grammar, never from the sub-span alone.
            extended_end = _following_composite_end(text, entry.resolution.match.end)
            if extended_end is not None:
                span_text = text[entry.resolution.match.start : extended_end]
        entry.derived = _derive(
            entry.spec,
            span_text,
            default_currency=entry_default_currency,
            default_currency_from=entry_currency_from,
            column_header=entry.resolution.row.column_header
            if entry.resolution.row is not None
            else None,
            caption=caption,
            cell_currency=(
                _currency_in(entry.resolution.row.value_cell)
                if entry.resolution.row is not None and entry.spec.unit_kind == "money"
                else None
            ),
            # The resolved row quote is printed evidence too: a table row that
            # says "rupees" once before a bare value cell still declares its
            # currency (borrowed only when the row names exactly one).
            row_text=entry.resolution.match.quote,
            default_currency_token=entry_currency_token,
        )
        if entry.derived.reason is not None:
            entry.rejection = Rejection(
                field=entry.name,
                predicate=entry.spec.predicate,
                reason=entry.derived.reason,
                detail=entry.derived.detail,
                quote=entry.quote,
            )

    _reroute_grade_entries(resolved)
    _apply_period_sources(resolved)

    # ``exam_name`` abstained (null quote, no resolved entry): the
    # counselling cross-guard keys on exactly this outcome, so a
    # counselling-schedule window quoted for registration dates abstains
    # as a consistent pair instead of one date surviving the verifier
    # and its twin rejecting (doc29: 2406 supported / 2407 rejected).
    exam_name_abstained = any(
        outcome.field == "exam_name" and outcome.outcome == "abstained"
        for outcome in result.outcomes
    )
    guards = _cross_guards(
        resolved,
        text=text,
        exam_name_abstained=exam_name_abstained,
        predicate_rules=predicate_rules,
    )

    context = _context_values(resolved)
    for entry in resolved:
        if entry.rejection is not None:
            result.rejections.append(entry.rejection)
            result.outcomes.append(_outcome(entry))
            logger.warning(
                "rejected %s (%s): %s", entry.name, entry.rejection.reason, entry.rejection.detail
            )
            continue
        guard = guards.get(entry.name)
        if guard is not None:
            guard_name, detail, guard_evidence = guard
            entry.rejection = Rejection(
                field=entry.name,
                predicate=entry.spec.predicate,
                reason="guard_violation",
                detail=detail,
                quote=entry.quote,
                guard=guard_name,
                guard_evidence=guard_evidence,
            )
            result.rejections.append(entry.rejection)
            result.outcomes.append(_outcome(entry))
            logger.warning("guard %s rejected %s: %s", guard_name, entry.name, detail)
            continue
        claim = _build_claim(
            entry,
            context=context,
            bands=bands,
            extraction_id=extraction_id,
            entity_id=entity_id,
            observed_at=observed_at,
            resolved=resolved,
            section_source=section_source,
        )
        if isinstance(claim, Rejection):
            entry.rejection = claim
            result.rejections.append(claim)
            result.outcomes.append(_outcome(entry))
            continue
        result.claims.append(claim)
        result.outcomes.append(_outcome(entry))
    return result


def _abstain_payload(field_name: str, extracted: ExtractedField | None) -> dict[str, Any] | None:
    """Normalise one model abstain flag; ``field`` is filled here, never trusted.

    The model may omit ``field`` (the prompt tells it to): the outer field key
    is the only authoritative name, so it always overwrites whatever was sent.
    """
    if extracted is None or extracted.abstain is None:
        return None
    payload = extracted.abstain.model_dump()
    payload["field"] = field_name
    return payload


def _outcome(entry: _ResolvedField) -> FieldOutcome:
    match = entry.resolution.match
    if entry.rejection is None:
        outcome = "resolved"
        if entry.derived_from:
            detail = f"derived_from:{entry.derived_from}"
        else:
            detail = match.mode if match is not None else ""
    elif entry.rejection.guard is not None:
        outcome = f"rejected_guard:{entry.rejection.guard}"
        detail = entry.rejection.detail
    elif entry.rejection.reason == "ambiguous_span":
        outcome = "ambiguous"
        detail = entry.rejection.detail
    elif entry.rejection.reason == "unresolved_span":
        outcome = "unresolved"
        detail = entry.rejection.detail
    else:
        outcome = "rejected"
        detail = f"{entry.rejection.reason}: {entry.rejection.detail}"
    return FieldOutcome(
        field=entry.name,
        predicate=entry.spec.predicate,
        outcome=outcome,
        detail=detail,
        quote=match.quote if match is not None else entry.extracted.quote,
        char_start=match.start if match is not None else None,
        char_end=match.end if match is not None else None,
        repaired=entry.resolution.repaired,
        disambiguation=entry.resolution.disambiguation,
        scope=entry.resolution.scope,
    )


def _quote_token_evidence(quote: str, code: str, quote_start: int) -> tuple[str, int, int] | None:
    """The verbatim token naming ``code`` inside a resolved quote, offset."""

    clean, mapping = canonicalise(quote)
    for match in _CURRENCY_CODE.finditer(clean):
        if match.group(1) == code:
            start = quote_start + mapping[match.start()][0]
            end = quote_start + mapping[match.end() - 1][1]
            return quote[mapping[match.start()][0] : mapping[match.end() - 1][1]], start, end
    return None


def _context_currency(
    resolved: list[_ResolvedField],
) -> tuple[str, str, tuple[str, int, int] | None] | None:
    """The document-level currency context, canonicalised (``rupees`` -> INR).

    Returns ``(code, source, token_evidence)`` where ``source`` is the recorded
    basis the money claim carries: the ``fee.currency`` sibling when one
    resolved, else the one money quote that prints a currency. Never inferred:
    zero tokens or two competing currencies return ``None`` and bare amounts
    refuse (the caller's per-span scoped token fallback is the last resort).
    """
    for entry in resolved:
        if entry.spec.predicate != "fee.currency" or entry.resolution.match is None:
            continue
        clean, _ = canonicalise(entry.resolution.match.quote)
        match = _CURRENCY_CODE.search(clean)
        if match is not None:
            evidence = _quote_token_evidence(
                entry.resolution.match.quote, match.group(1), entry.resolution.match.start
            )
            return match.group(1), f"sibling:{entry.spec.predicate}", evidence
    money_codes: dict[str, _ResolvedField] = {}
    for entry in resolved:
        if entry.spec.unit_kind != "money" or entry.resolution.match is None:
            continue
        for code in _currencies_in(entry.resolution.match.quote):
            money_codes.setdefault(code, entry)
    if len(money_codes) == 1:
        code, entry = next(iter(money_codes.items()))
        evidence = _quote_token_evidence(
            entry.resolution.match.quote,
            code,
            entry.resolution.match.start,  # type: ignore[union-attr]
        )
        return code, f"sibling:{entry.spec.predicate}", evidence
    if len(money_codes) > 1:
        return None
    # No quote-derived context: the caller falls back to the currency token
    # printed inside each money span's own page/section scope, else the
    # document's single distinct token (``_scoped_document_currency``,
    # ``document_single_token`` borrow, derivation v10).
    return None


def _sibling_period_value(text: str) -> str | None:
    """Canonical claim period for a period sibling's quoted text.

    Accepts both the printed phrase (``per annum``) and the narrowed
    ``fee.period`` vocabulary (``year`` | ``semester`` | ``month``). Anything
    else returns ``None``: an unmappable phrase is not a period.
    """
    period = _period_from_span(text)
    if period is not None:
        return period
    return _DOCUMENT_PERIOD_WORDS.get(text.strip().casefold())


def printed_period(text: str) -> str | None:
    """The claim period a printed fragment names, or ``None``.

    The public vocabulary reader for document-level context claims: the ingest
    stage maps a stored ``fee.period`` / ``placement.salary_period`` claim with
    exactly the same words extraction uses, so a joined period is never a
    second, looser regex.
    """
    return _sibling_period_value(text)


def printed_currency(text: str) -> str | None:
    """The currency code a printed fragment names, after canonicalisation."""
    return _currency_in(text)


def _apply_period_sources(resolved: list[_ResolvedField]) -> None:
    """Fill a money field's period from the sibling claim the schema names.

    A fee table prints the period once (a header or a note), not on every
    cell. When a money span carries no period of its own, the sibling named by
    ``FieldSpec.period_source`` (``fee.period``, ``placement.salary_period``)
    supplies it from its own quoted claim, and the money claim records that
    provenance. A money field whose period is still missing is left ``None``
    and is rejected downstream by ``period_required`` — never defaulted.
    """
    by_name = {entry.name: entry for entry in resolved}
    for entry in resolved:
        if entry.rejection is not None or entry.derived is None:
            continue
        if entry.derived.period is not None or entry.spec.period_source is None:
            continue
        sibling = by_name.get(entry.spec.period_source)
        if sibling is None or sibling.rejection is not None:
            continue
        if sibling.derived is None or sibling.derived.value is None:
            continue
        period = _sibling_period_value(str(sibling.derived.value))
        if period is None:
            continue
        sibling_match = sibling.resolution.match
        entry.derived = replace(
            entry.derived,
            period=period,
            period_from=sibling.spec.predicate,
            period_token=sibling_match.quote if sibling_match is not None else None,
            period_token_start=sibling_match.start if sibling_match is not None else None,
            period_token_end=sibling_match.end if sibling_match is not None else None,
        )


def _context_values(resolved: list[_ResolvedField]) -> dict[str, JsonScalar]:
    values: dict[str, JsonScalar] = {}
    for entry in resolved:
        if entry.spec.context and entry.derived is not None and entry.derived.value is not None:
            values[entry.name] = entry.derived.value
    return values


def _quote_guard(entry: _ResolvedField, text: str) -> tuple[str, str, dict[str, Any] | None] | None:
    """Content guards the field spec declares, applied to the resolved quote.

    ``quote_rejects`` pins a measured wrong-field shape: the quote resolves, but
    it is a different kind of statement (a legislative establishment clause in
    a recognition slot) and must never become this field's claim.
    ``quote_requires`` is the positive side: the field's own vocabulary must
    appear in the quote or in the row/column label that locates it (a count
    nobody calls eligible is not an eligible count, whatever its digits).

    ``affiliated_university`` has a deterministic neighbourhood guard: the
    proposal abstains (guard rejection, no claim) unless explicit
    affiliation wording appears within ``AFFILIATION_NEIGHBOURHOOD_CHARS``
    of the resolved span in ``text``. A bare name span — self-name,
    footer/header, publisher imprint — never passes on span luck.

    The registration predicates and ``exam.fee`` have the mirror-image
    neighbourhood guard (``scrutiny_window``): scrutiny-fee wording
    within ``REGISTRATION_NEIGHBOURHOOD_CHARS`` of the resolved span
    rejects coded, because a bare date/amount fragment quoted from next
    door to the scrutiny sentence is that sentence's window, not
    registration evidence.

    ``exam.cycle_year`` has the weak-span guard
    (``cycle_year_weak_span``): year digits embedded in a longer digit
    sequence, or a bare file-reference segment with no cycle wording in
    the neighbourhood, reject coded (2462/2458/2444 shapes — the same
    shape was verifier-supported for some claims and rejected for
    others, the inconsistency this deterministic guard removes).

    Returns ``(guard_name, detail, guard_evidence)`` for the rejection,
    or ``None``. The evidence carries the matched token(s), the bounded
    neighbourhood excerpt and the distance from the span, so the stored
    record reconstructs the trigger without reopening the document.
    """
    spec = entry.spec
    match = entry.resolution.match
    if match is None:
        return None
    quote = match.quote
    if spec.predicate.endswith("affiliated_university"):
        lo = max(0, match.start - AFFILIATION_NEIGHBOURHOOD_CHARS)
        hi = min(len(text), match.end + AFFILIATION_NEIGHBOURHOOD_CHARS)
        neighbourhood = text[lo:hi]
        if _AFFILIATION_WORDING.search(neighbourhood) is None and (
            _AFFILIATION_UNDER.search(neighbourhood) is None
        ):
            return (
                "affiliation_wording_missing",
                "the quote's neighbourhood prints no explicit affiliation "
                "wording (affiliat* / 'under <Name> University'); a bare "
                "university name (self-name, footer/header or publisher "
                "imprint) is not affiliation evidence",
                # The guard fires on an absence: no token matched, so the
                # evidence is the excerpt that proves it (distance None)
                # plus the patterns that were searched for.
                _guard_evidence(
                    text,
                    match.start,
                    match.end,
                    [],
                    neighbourhood_chars=AFFILIATION_NEIGHBOURHOOD_CHARS,
                    searched_for=[
                        _AFFILIATION_WORDING.pattern,
                        _AFFILIATION_UNDER.pattern,
                    ],
                ),
            )
    if spec.predicate == "exam.cycle_year":
        weak = _cycle_year_weak_span(text, match.start, match.end)
        if weak is not None:
            token, kind, token_start, token_end = weak
            evidence = _guard_evidence(
                text,
                match.start,
                match.end,
                [(token, token_start, token_end)],
                neighbourhood_chars=CYCLE_YEAR_NEIGHBOURHOOD_CHARS,
            )
            if kind == "embedded_digit_sequence":
                return (
                    "cycle_year_weak_span",
                    f"the cycle_year digits {token!r} are part of a longer "
                    "digit sequence (>=6 digits) in the document; a year "
                    "inside a compact date/number is not standalone "
                    "cycle evidence",
                    evidence,
                )
            if kind == "bare_year_no_cycle_wording":
                return (
                    "cycle_year_weak_span",
                    f"the cycle_year token {token!r} is a bare year in a "
                    "batch-list context with no academic-year/session "
                    "wording in its neighbourhood; a batch row label "
                    "is not cycle evidence",
                    evidence,
                )
            return (
                "cycle_year_weak_span",
                f"the cycle_year token {token!r} is a bare file-reference "
                "segment with no academic-year/session wording in its "
                "neighbourhood; a path segment is not cycle evidence",
                evidence,
            )
    for pattern in spec.quote_rejects:
        matched = re.search(pattern, quote)
        if matched is not None:
            return (
                f"quote_rejects:{spec.predicate}",
                "the quote is a known wrong-field shape for "
                f"{spec.predicate} (a different kind of statement, not this field's evidence)",
                _guard_evidence(
                    text,
                    match.start,
                    match.end,
                    [
                        (
                            matched.group(0),
                            match.start + matched.start(),
                            match.start + matched.end(),
                        )
                    ],
                ),
            )
    if spec.predicate in _SCRUTINY_GUARD_PREDICATES:
        # Neighbourhood scrutiny guard (doc192/doc146 shapes): the quote
        # itself is a bare date/amount fragment, but the scrutiny-fee
        # wording that owns the window sits just outside the span. The
        # quote-only rejects above cannot see it; the ±200 neighbourhood
        # can. Genuine registration windows carry no scrutiny wording
        # nearby and are unaffected.
        neighbourhood = _span_neighbourhood(
            text, match.start, match.end, REGISTRATION_NEIGHBOURHOOD_CHARS
        )
        english_scrutiny = _SCRUTINY_ENGLISH.search(neighbourhood) is not None
        hindi_scrutiny_pair = (
            _SCRUTINY_TOKEN.search(neighbourhood) is not None and "शुल्क" in neighbourhood
        )
        if english_scrutiny or hindi_scrutiny_pair:
            lo = max(0, match.start - REGISTRATION_NEIGHBOURHOOD_CHARS)
            tokens = [
                (item.group(0), lo + item.start(), lo + item.end())
                for item in _SCRUTINY_TOKEN.finditer(neighbourhood)
            ]
            tokens.extend(
                (item.group(0), lo + item.start(), lo + item.end())
                for item in re.finditer("शुल्क", neighbourhood)
            )
            return (
                "scrutiny_window",
                "the quote's neighbourhood prints scrutiny-fee wording "
                "(scrutiny / स्कूटनी·स्क्यूटनी with शुल्क); a scrutiny-fee "
                "window is not exam registration (nor the exam fee), "
                "whatever bare date or amount the quote fragments",
                _guard_evidence(text, match.start, match.end, tokens),
            )
        if spec.predicate == "exam.fee":
            # Admission-DD guard (derivation v12, doc450 2622 shape): the
            # amount fragment sits beside admission demand-draft wording
            # (``प्रवेश राशि`` on its own, or a demand draft demanded for
            # admission/constituent joining) — an admission payment, never
            # the exam fee.
            lo = max(0, match.start - REGISTRATION_NEIGHBOURHOOD_CHARS)
            amount_match = _ADMISSION_AMOUNT_HI.search(neighbourhood)
            dd_matches = list(_DEMAND_DRAFT_TOKEN.finditer(neighbourhood))
            context_match = _ADMISSION_DD_CONTEXT.search(neighbourhood)
            if amount_match is not None or (dd_matches and context_match is not None):
                tokens = [
                    (item.group(0), lo + item.start(), lo + item.end()) for item in dd_matches
                ]
                for item in _ADMISSION_AMOUNT_HI.finditer(neighbourhood):
                    tokens.append((item.group(0), lo + item.start(), lo + item.end()))
                if context_match is not None:
                    tokens.append(
                        (
                            context_match.group(0),
                            lo + context_match.start(),
                            lo + context_match.end(),
                        )
                    )
                return (
                    "admission_dd_fee",
                    "the quote's neighbourhood prints admission demand-draft "
                    "wording (प्रवेश राशि / demand draft with admission or "
                    "constituent context); an admission payment demanded by "
                    "draft is not the exam fee",
                    _guard_evidence(text, match.start, match.end, tokens),
                )
    if spec.quote_requires:
        row = entry.resolution.row
        # CR-36: the guard trusts only resolved text — the quote itself, the
        # resolved row label/header cells, and the context anchor only when
        # it resolved in the source: either the resolver stamped it
        # (``context_span`` present) or the model's context verbatim occurs
        # within the bounded neighbourhood of the span (the printed label
        # beside a bare value). Wording the model asserts but the document
        # never printed there cannot satisfy the guard.
        resolved_context = (
            entry.resolution.context_quote if entry.resolution.context_span is not None else None
        )
        if resolved_context is None:
            raw_context = (entry.extracted.context or "").strip()
            if raw_context:
                lo = max(0, match.start - CONTEXT_WINDOW_CHARS)
                hi = min(len(text), match.end + CONTEXT_WINDOW_CHARS)
                if raw_context in text[lo:hi]:
                    resolved_context = raw_context
        scope_text = " ".join(
            part
            for part in (
                quote,
                resolved_context,
                row.row_label if row is not None else None,
                row.column_header if row is not None else None,
            )
            if part
        )
        if re.search(spec.quote_requires, scope_text) is None:
            return (
                f"quote_requires:{spec.predicate}",
                "the quote (and its row/column labels) never uses "
                f"{spec.predicate}'s own scope wording",
                # Absence guard: no token matched (distance None).
                _guard_evidence(text, match.start, match.end, []),
            )
    return None


#: Generic institution vocabulary for the ``exam.state`` guard below. A
#: Titlecase token outside this set is a state-name candidate ("Maharashtra"
#: in "Maharashtra State Common Entrance Test Cell"); every token of a bare
#: generic institution name ("State Common Entrance Test Cell") is in it.
_EXAM_STATE_GENERIC = frozenset(
    {
        "state",
        "government",
        "common",
        "entrance",
        "test",
        "cell",
        "board",
        "council",
        "university",
        "college",
        "institute",
        "institution",
        "authority",
        "commission",
        "committee",
        "department",
        "ministry",
        "directorate",
        "corporation",
        "society",
        "trust",
        "academy",
        "national",
        "central",
        "sciences",
        "science",
        "health",
        "medical",
        "technology",
        "education",
        "technical",
        "paramedical",
        "of",
        "and",
        "the",
        "for",
    }
)


#: Canonical state vocabulary (derivation v11): the single list declared in
#: ``config/countries.yaml`` for every enabled country. The guard below reads
#: it from the registry file — never a second list compiled into this module.
@dataclass(frozen=True)
class _CanonicalState:
    code: str
    name_en: tuple[str, ...]
    name_hi: tuple[str, ...]


@cache
def _canonical_states_from(path: str) -> tuple[_CanonicalState, ...]:
    source = Path(path)
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ValueError(f"{source}: cannot read the country registry: {exc}") from exc
    states: list[_CanonicalState] = []
    for country in (data.get("countries") or {}).values():
        if not isinstance(country, dict) or not country.get("enabled"):
            continue
        for entry in country.get("states") or []:
            if not isinstance(entry, dict):
                raise ValueError(f"{source}: state entries must be mappings, got {entry!r}")
            code = str(entry.get("code") or "").strip()
            name = str(entry.get("name") or "").strip()
            hindi = str(entry.get("hindi") or "").strip()
            if not code or not name or not hindi:
                raise ValueError(
                    f"{source}: state entry {entry!r} must declare code, name and hindi"
                )
            states.append(
                _CanonicalState(
                    code=code,
                    name_en=tuple(name.casefold().split()),
                    name_hi=tuple(hindi.split()),
                )
            )
    if not states:
        raise ValueError(
            f"{source}: no enabled country declares a `states` vocabulary; the "
            "exam.state guard cannot run without the canonical list"
        )
    codes = [state.code for state in states]
    if len(set(codes)) != len(codes):
        raise ValueError(f"{source}: duplicate state codes in the canonical vocabulary")
    return tuple(states)


def _canonical_states() -> tuple[_CanonicalState, ...]:
    from fmd.paths import resolve_config_dir

    return _canonical_states_from(str(resolve_config_dir() / "countries.yaml"))


#: Standalone-token boundaries for state matching (derivation v11): a token
#: is a maximal run outside whitespace and the punctuation a printed
#: notification separates words with. Dots stay inside a token so a dotted
#: abbreviation ("U.P.") is one token, while a composite abbreviation glued
#: to another word ("राज.सरकार") stays ONE token that equals no canonical
#: form — substring/abbreviation-composite matching is the hole this closes.
_STATE_TOKEN = re.compile(r"[^\s,;:()\[\]{}<>\"'/\\|]+")
#: The standard printed abbreviation shapes: dotted initials ("U.P.",
#: "U.P") or an all-caps short code ("UP").
_STATE_ABBREV_TOKEN = re.compile(r"[A-Z](?:\.[A-Z])+\.?|[A-Z]{2,}")


def _state_token_stream(text: str | None) -> list[str]:
    if not text:
        return []
    return _STATE_TOKEN.findall(text)


def _state_abbrev_code(token: str, codes: frozenset[str]) -> str | None:
    """The canonical code a standalone abbreviation token names, or ``None``."""

    if _STATE_ABBREV_TOKEN.fullmatch(token) is None:
        return None
    letters = token.replace(".", "")
    return letters if letters in codes else None


def _source_stream_has_state(
    stream: list[str], state: _CanonicalState, codes: frozenset[str]
) -> bool:
    """True when ``stream`` prints ``state`` as standalone token(s).

    English full names count only Titlecase (the ratified candidate rule:
    all-caps acronyms and lowercase mentions never certify a state, so a
    lowercase quote cannot save itself — the Lucknow shape); Hindi full
    names and standard abbreviations match token-for-token.
    """
    if _state_abbrev_code_any(stream, state.code, codes):
        return True
    en = state.name_en
    hi = state.name_hi
    for start in range(len(stream)):
        if start + len(en) <= len(stream) and all(
            token[:1].isupper() and not token.isupper() and token.rstrip(".").casefold() == wanted
            for token, wanted in zip(stream[start : start + len(en)], en, strict=True)
        ):
            return True
        if start + len(hi) <= len(stream) and all(
            token.rstrip(".") == wanted
            for token, wanted in zip(stream[start : start + len(hi)], hi, strict=True)
        ):
            return True
    return False


def _state_abbrev_code_any(stream: list[str], code: str, codes: frozenset[str]) -> bool:
    return any(_state_abbrev_code(token, codes) == code for token in stream)


def _state_value_codes(text: str, states: tuple[_CanonicalState, ...]) -> set[str]:
    """Canonical codes the derived VALUE itself names.

    Case-insensitive on the value side (the value is the quote's own text):
    a full English/Hindi name as the whole value or as standalone tokens
    inside an institution name, or a standard abbreviation token.
    """

    codes = frozenset(state.code for state in states)
    stream = _state_token_stream(text)
    found: set[str] = set()
    for token in stream:
        code = _state_abbrev_code(token.rstrip("."), codes) or _state_abbrev_code(
            token.upper().rstrip("."), codes
        )
        if code is not None and re.fullmatch(r"[A-Za-z.]+", token):
            found.add(code)
    folded = [token.rstrip(".").casefold() for token in stream]
    stripped = [token.rstrip(".") for token in stream]
    for state in states:
        en, hi = state.name_en, state.name_hi
        for sequence, haystack in ((en, folded), (hi, stripped)):
            width = len(sequence)
            if any(
                tuple(haystack[start : start + width]) == sequence
                for start in range(len(haystack) - width + 1)
            ):
                found.add(state.code)
                break
    return found


def _exam_state_value_matches(value: Any, sources: list[str | None]) -> bool:
    """True when a canonical state token matching the derived value is printed.

    Derivation v11 rule: the guard requires a CANONICAL state token (full
    English/Hindi name or standard abbreviation from ``config/countries.yaml``)
    matched as a standalone token in the quote/context/head sources.

    - A value naming exactly one canonical state (itself, or an institution
      name carrying that state's token) passes only when THAT state is printed
      standalone in a source. An unrelated token ("Lucknow" for a "Uttar
      Pradesh" value) never saves it.
    - A value naming several canonical states, or a specific non-canonical
      value (``राज.सरकार`` — an abbreviation fragment glued inside a composite
      token, a city, an invented name), abstains coded.
    - A GENERIC derived value (a bare institution name with no state word of
      its own) keeps the ratified legacy shape, tightened to the canonical
      vocabulary: any canonical state token printed standalone in the
      quote/context/sibling head passes (2371/2380 shapes); none rejects
      (2344 shape).
    """

    text = str(value or "")
    states = _canonical_states()
    codes = frozenset(state.code for state in states)
    streams = [_state_token_stream(source) for source in sources]
    value_codes = _state_value_codes(text, states)
    if len(value_codes) > 1:
        return False
    if value_codes:
        (code,) = tuple(value_codes)
        state = next(item for item in states if item.code == code)
        return any(_source_stream_has_state(stream, state, codes) for stream in streams)
    tokens = _state_token_stream(text)
    generic_words = {
        token.rstrip(".").casefold() for token in tokens if any(char.isalpha() for char in token)
    }
    if generic_words - _EXAM_STATE_GENERIC:
        return False
    return any(
        _source_stream_has_state(stream, state, codes) for stream in streams for state in states
    )


def _exam_state_searched_for(value: Any) -> list[str]:
    """Canonical token patterns the ``exam.state`` guard searched for.

    Absence-guard evidence (as the affiliation guard records): a value
    naming exactly one canonical state narrows the search to that state's
    English/Hindi names + code; any other value searched the whole
    canonical vocabulary. The standard-abbreviation/token patterns that
    define "standalone token" close the list. ``tokens=[]`` /
    ``distance_chars=null`` semantics stay: nothing matched.
    """
    states = _canonical_states()
    value_codes = _state_value_codes(str(value or ""), states)
    if len(value_codes) == 1:
        (code,) = tuple(value_codes)
        targets = [state for state in states if state.code == code]
    else:
        targets = list(states)
    patterns: list[str] = []
    for state in targets:
        patterns.append(f"canonical_state_name_en:{' '.join(state.name_en)}")
        patterns.append(f"canonical_state_name_hi:{' '.join(state.name_hi)}")
        patterns.append(f"canonical_state_code:{state.code}")
    patterns.append(_STATE_ABBREV_TOKEN.pattern)
    patterns.append(_STATE_TOKEN.pattern)
    return patterns


#: Canonical exam-state binding vocabulary (derivation v17): the single
#: phrase list shared by this extraction guard and the verifier prompts
#: (verify@v10 mirrors it verbatim; a parity test reads both lists so
#: neither side can drift). ``<state>`` stands for the canonical state
#: name/code the derived value names. A canonical state token printed
#: only inside an institution name/address/letterhead matches NONE of
#: these phrases (claims 1399/1465: "Rajasthan" inside "Rajasthan
#: University of Health Sciences" over a RUHS CUET counselling notice;
#: claim 2753 council-adjective shape) and abstains coded. The genuine
#: header shapes bind under these phrases: "<State> State Common
#: Entrance Test Cell" (doc45 family), "<State> Entrance Test",
#: "state-level examination", "conducted by <State>".
EXAM_STATE_BINDING_PHRASES: tuple[str, ...] = (
    "state-level examination",
    "state-level entrance",
    "state-level test",
    "state-level exam",
    "state entrance",
    "state common entrance",
    "conducted by the state",
    "held by the state",
    "organised by the state",
    "organized by the state",
    "examination authority of the state",
    "<state> entrance",
    "<state> joint entrance",
    "<state> common entrance",
    "<state> state common entrance",
    "<state> examination",
    "<state> exam",
    "<state> test",
    "<state> authority",
    "<state> entrance authority",
    "<state> examination authority",
    "entrance authority of <state>",
    "examination authority of <state>",
    "entrance cell of <state>",
    "examination board of <state>",
    "conducted by <state>",
    "held by <state>",
    "organised by <state>",
    "organized by <state>",
    "<state> प्रवेश",
    "<state> परीक्षा",
    "प्रवेश <state>",
    "परीक्षा <state>",
)

#: Generic (state-name-free) families implementing the phrases above.
_EXAM_STATE_BINDING_GENERIC: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bstate[-\s]level\s+(?:examination|entrance|test|exam)\b"),
    re.compile(r"(?i)\bstate\s+(?:common\s+)?entrance(?:\s+(?:test|examination|exam))?\b"),
    re.compile(
        r"(?i)\b(?:conducted|held|organised|organized|conducts)\s+by\s+"
        r"(?:the\s+)?state\b"
    ),
    re.compile(r"(?i)\bexamination\s+authority\s+of\s+(?:the\s+)?state\b"),
)


def _exam_state_binding_searched_for(value: Any) -> list[str]:
    """The binding phrases the guard searched (absence evidence)."""
    states = _canonical_states()
    value_codes = _state_value_codes(str(value or ""), states)
    targets = (
        [state for state in states if state.code in value_codes] if value_codes else list(states)
    )
    patterns: list[str] = [f"binding_phrase:{phrase}" for phrase in EXAM_STATE_BINDING_PHRASES]
    for state in targets:
        patterns.append(f"binding:{' '.join(state.name_en)}_entrance_or_examination")
        patterns.append(f"binding:entrance_authority_of_{' '.join(state.name_en)}")
        patterns.append(f"binding:conducted_by_{' '.join(state.name_en)}")
    patterns.append("neighbourhood_chars:200")
    return patterns


def exam_state_binding_in(text: str | None, value: Any) -> bool:
    """True when ``text`` prints exam-binding wording for ``value``'s state.

    The single shared implementation of ``EXAM_STATE_BINDING_PHRASES``:
    the extraction guard searches the ±200 neighbourhood of the state
    span with it, and the verifier backstop searches the judgement
    window with it for legacy (unstamped) state claims. Generic phrases
    fire on their own; ``<state>`` phrases are restricted to the
    canonical states the VALUE names (any canonical state for a generic
    institution-name value, mirroring the token rule beside it).
    Proximity alone (a state token near any exam word, or a state code
    with an exam word nearby) is NOT binding (derivation v17).
    """
    if not text or not text.strip():
        return False
    if any(pattern.search(text) for pattern in _EXAM_STATE_BINDING_GENERIC):
        return True
    states = _canonical_states()
    value_codes = _state_value_codes(str(value or ""), states)
    targets = (
        [state for state in states if state.code in value_codes] if value_codes else list(states)
    )
    if not targets:
        return False
    alt_en = "|".join(r"\s+".join(re.escape(word) for word in state.name_en) for state in targets)
    alt_hi = "|".join(" ".join(re.escape(word) for word in state.name_hi) for state in targets)
    dynamic: tuple[str, ...] = (
        rf"(?i)\b(?:{alt_en})\s+(?:state\s+)?(?:joint\s+)?(?:common\s+)?(?:entrance|examination|exam|test)\b",
        rf"(?i)\b(?:{alt_en})\s+(?:entrance\s+)?(?:examination\s+)?authority\b",
        rf"(?i)\b(?:entrance|examination)\s+(?:test\s+|exam\s+)?"
        rf"(?:cell|authority|board|council|commission)?\s*of\s+(?:the\s+)?(?:{alt_en})\b",
        rf"(?i)\b(?:conducted|held|organised|organized)\s+by\s+(?:the\s+)?(?:{alt_en})\b",
        rf"(?:{alt_hi})\s*(?:प्रवेश|परीक्षा)",
        rf"(?:प्रवेश|परीक्षा)[^\n]{{0,40}}?(?:{alt_hi})",
    )
    return any(re.search(pattern, text) for pattern in dynamic)


def _exam_state_bound(
    text: str | None,
    match: Any,
    sources: list[str | None],
    value: Any,
) -> bool:
    """True when exam-binding wording ties the state token to an exam.

    The neighbourhood is ±200 chars around the resolved state span in the
    document text (the registration-guard convention); without text/span
    the quote+context+sibling-head sources are searched instead.
    """
    if text and match is not None:
        neighbourhood = _span_neighbourhood(text, match.start, match.end, 200)
    else:
        neighbourhood = " ".join(part for part in sources if part)
    return exam_state_binding_in(neighbourhood, value)


def _cross_guards(
    resolved: list[_ResolvedField],
    *,
    text: str | None = None,
    exam_name_abstained: bool = False,
    predicate_rules: Any | None = None,
) -> dict[str, tuple[str, str, dict[str, Any] | None]]:
    """Semantic guards that hold regardless of what the model said.

    Each guard is ``(guard_name, detail, guard_evidence)``; the evidence
    is the trigger token(s), bounded neighbourhood excerpt and distance
    from the guarded span (see ``_guard_evidence``), or ``None`` when no
    resolved span/text is available to excerpt.
    """
    guards: dict[str, tuple[str, str, dict[str, Any] | None]] = {}
    by_predicate = {
        entry.spec.predicate: entry
        for entry in resolved
        if entry.rejection is None and entry.derived is not None
    }

    def _evidence_for(
        name: str,
        tokens: list[tuple[str, int, int]],
        *,
        searched_for: list[str] | None = None,
    ) -> dict[str, Any] | None:
        if not text:
            return None
        entry = next((item for item in resolved if item.name == name), None)
        if entry is None or entry.resolution.match is None:
            return None
        match = entry.resolution.match
        return _guard_evidence(text, match.start, match.end, tokens, searched_for=searched_for)

    def values(predicate: str) -> tuple[str, Any] | None:
        entry = by_predicate.get(predicate)
        if entry is None or entry.derived is None or entry.derived.value is None:
            return None
        return entry.name, entry.derived.value

    placed = values("placement.placed_count")
    eligible = values("placement.eligible_count")
    rate = values("placement.rate")

    if placed is not None and eligible is not None:
        placed_value = float(placed[1])
        eligible_value = float(eligible[1])
        if placed_value > eligible_value:
            guards[placed[0]] = (
                "placed_exceeds_eligible",
                f"placed {placed_value:g} exceeds eligible {eligible_value:g}",
                _evidence_for(placed[0], []),
            )
    if rate is not None:
        rate_value = float(rate[1])
        if rate_value > 1.0:
            guards[rate[0]] = (
                "placement_rate_above_100",
                f"placement rate {rate_value:g} exceeds 100%",
                _evidence_for(rate[0], []),
            )
        elif eligible is not None:
            eligible_value = float(eligible[1])
            implied = rate_value * eligible_value
            implied = min(implied, eligible_value)
            if placed is not None:
                placed_value = float(placed[1])
                tolerance = max(1.0, 0.05 * eligible_value)
                if abs(implied - placed_value) > tolerance:
                    guards[rate[0]] = (
                        "rate_inconsistent_with_counts",
                        f"rate {rate_value:g} x eligible {eligible_value:g} = "
                        f"{implied:.0f}, not placed {placed_value:g}",
                        _evidence_for(rate[0], []),
                    )

    # The sanctioned-intake bound. `seats.intake` is the row-scoped value the
    # seat_matrix schema emits for a programme row; `seats.total` exists only
    # when the document itself states an aggregate ("Total" row). Both bound a
    # row's quota/admitted counts — the aggregate is still an upper bound — but
    # a per-row guard against the aggregate alone would be weaker than one
    # against the row's own intake, so the row-scoped bound is checked first.
    intake = values("seats.intake")
    total = values("seats.total")
    sanctioned = intake or total
    government = values("seats.government_quota")
    management = values("seats.management_quota")
    if sanctioned is not None:
        total_value = float(sanctioned[1])
        for quota in (government, management):
            if quota is not None and float(quota[1]) > total_value:
                guards[quota[0]] = (
                    "quota_exceeds_sanctioned_intake",
                    f"quota {float(quota[1]):g} exceeds sanctioned intake {total_value:g}",
                    _evidence_for(quota[0], []),
                )
        if government is not None and management is not None:
            combined = float(government[1]) + float(management[1])
            if combined > total_value:
                for quota in (government, management):
                    guards.setdefault(
                        quota[0],
                        (
                            "quotas_exceed_sanctioned_intake",
                            f"quota total {combined:g} exceeds sanctioned intake {total_value:g}",
                            _evidence_for(quota[0], []),
                        ),
                    )
    admitted = values("seats.admitted")
    if sanctioned is not None and admitted is not None:
        total_value = float(sanctioned[1])
        admitted_value = float(admitted[1])
        if admitted_value > total_value:
            guards[admitted[0]] = (
                "admitted_exceeds_sanctioned_intake",
                f"admitted {admitted_value:g} exceeds sanctioned intake {total_value:g}",
                _evidence_for(admitted[0], []),
            )

    # accreditation.body is the issuer of the grade/status/validity record the
    # document prints. It is an orphan when no record resolved beside it AND
    # its own quote carries no issuing wording: a nearby organisation mention
    # (NIRF, Parliament, a ministry) is not an accreditation body. When a
    # record was attempted and all failed, the reason says so; otherwise the
    # body simply stands alone and is named an orphan. The measured shape was
    # ICAR quoted as the body from an acknowledgement while the status quote
    # was a curriculum sentence.
    body_entry = by_predicate.get("accreditation.body")
    if body_entry is not None:
        records = (
            "accreditation.naac_grade",
            "accreditation.recognition_status",
            "accreditation.institution_recognition_status",
            "accreditation.valid_until",
        )
        attempted = any(entry.spec.predicate in records for entry in resolved)
        record_resolved = any(values(predicate) is not None for predicate in records)
        quote = body_entry.resolution.match.quote if body_entry.resolution.match is not None else ""
        if not record_resolved and _ISSUING_WORDING.search(quote) is None:
            guards[body_entry.name] = (
                "body_without_a_record" if attempted else "orphan_body",
                "no grade/status/validity record accompanies the quoted body and the "
                "quote itself carries no issuing wording; a nearby organisation "
                "mention is not an accreditation body",
                _evidence_for(body_entry.name, []),
            )

    # exam.state (ratified extract phase-3, tightened extract phase-3 #3):
    # the same institution-name/head inference was absent-rejected for one
    # claim (2344, repair-rejected 2350) and supported for others
    # (2355/2360) by the verifier, which adjudicates quote-vs-predicate with
    # no deterministic rule. The one rule: a state claim is valid iff a
    # state-name token matching the DERIVED VALUE (see
    # ``_exam_state_value_matches``) appears in the state's own quote, in
    # the context the extractor cited for this field, or in a sibling head
    # quote (exam_name / scope) of the same document — a specific value
    # needs its own token/abbreviation ("U.P." passes via "U.P.", never via
    # an unrelated "Lucknow"), while a generic institution-name value keeps
    # the any-candidate rule (2371/2380). No matching token anywhere in
    # those sources rejects coded; an institution name whose printed name
    # carries the state token ("Maharashtra State ... Cell") is valid
    # evidence for that state. Derivation v11 tightens "token" to a
    # CANONICAL standalone token (config/countries.yaml vocabulary): a
    # non-canonical specific value (doc351 ``राज.सरकार``) abstains coded
    # even when its own fragment appears in the quote.
    state_entry = by_predicate.get("exam.state")
    if state_entry is not None:
        by_name = {entry.name: entry for entry in resolved}

        def _head_text(entry: _ResolvedField | None) -> list[str | None]:
            if entry is None:
                return []
            quote = entry.resolution.match.quote if entry.resolution.match is not None else None
            return [quote or entry.extracted.quote, entry.extracted.context]

        sources: list[str | None] = [
            state_entry.resolution.match.quote
            if state_entry.resolution.match is not None
            else None,
            state_entry.extracted.quote,
            state_entry.extracted.context,
        ]
        for sibling_name in ("exam_name", "scope"):
            sources.extend(_head_text(by_name.get(sibling_name)))
        derived_value = state_entry.derived.value if state_entry.derived is not None else None
        if not _exam_state_value_matches(derived_value, sources):
            guards[state_entry.name] = (
                "exam_state_token_missing",
                "no canonical state token (full English/Hindi state name or "
                "standard abbreviation, standalone) matching the derived state "
                "value appears in the quote, the extractor-cited context, or a "
                "sibling head quote (exam_name/scope); a generic institution "
                "name states no state",
                _evidence_for(
                    state_entry.name,
                    [],
                    searched_for=_exam_state_searched_for(derived_value),
                ),
            )
        elif not _exam_state_bound(
            text,
            state_entry.resolution.match,
            sources,
            derived_value,
        ):
            # Derivation v16 binding prong: the canonical token matched,
            # but nothing in the ±200 neighbourhood ties that state to an
            # exam (a council/institution adjective, an address) — the
            # claim abstains coded instead of publishing a name-inferred
            # state. Non-exam documents abstain here too: the verifier's
            # exam_state_guard_passed override never stamps a claim this
            # guard already refused.
            guards[state_entry.name] = (
                "exam_state_unbound",
                "a canonical state token matching the derived state value "
                "appears in the quote/context/head sources, but the ±200 "
                "neighbourhood prints no wording binding that state to an "
                "exam (state-level/state-entrance phrasing, conducted-by, "
                "'<State> entrance', examination authority of the state); "
                "a state token inside an institution name or address alone "
                "states no exam scope",
                _evidence_for(
                    state_entry.name,
                    [],
                    searched_for=_exam_state_binding_searched_for(derived_value),
                ),
            )

    # exam.scope (derivation v16): the derived VALUE must be a canonical
    # registry scope term. An institution/exam-authority name quoted as
    # the scope (claim 2117 shape) abstains coded. The vocabulary is
    # registry data (``value_terms`` in config/predicates.yaml); without a
    # predicate registry this guard cannot read it and does not fire
    # (the verifier's identical guard backstops at verify time).
    scope_entry = by_predicate.get("exam.scope")
    if scope_entry is not None and scope_entry.name not in guards and predicate_rules is not None:
        from fmd.score.predicates import PredicateRegistry, value_matches_terms

        registry = (
            predicate_rules
            if hasattr(predicate_rules, "resolve")
            else PredicateRegistry.from_config(predicate_rules)
        )
        scope_rule = registry.resolve("exam.scope")
        scope_value = scope_entry.derived.value if scope_entry.derived is not None else None
        if (
            scope_rule is not None
            and scope_rule.value_terms
            and not value_matches_terms(scope_value, scope_rule.value_terms)
        ):
            guards[scope_entry.name] = (
                "exam_scope_value_not_canonical",
                f"the derived exam.scope value {scope_value!r} is not a "
                "canonical scope term (national/state/university-level/"
                "district/… per config/predicates.yaml value_terms); an "
                "institution or authority name is not an exam scope",
                _evidence_for(
                    scope_entry.name,
                    [],
                    searched_for=list(scope_rule.value_terms),
                ),
            )

    # Counselling-schedule windows are not exam registration (doc29
    # shape): when counselling wording marks the window as a counselling
    # schedule, the opens/closes dates (and the exam fee) abstain coded as
    # a consistent UNKNOWN set — never one date through and its twin
    # rejected downstream. A doc whose genuine registration window carries
    # no counselling wording nearby and no counselling-schedule heading in
    # the head still passes, whatever ``exam_name`` did.
    #
    # Two evidence prongs (derivation v8; the v7 AND-conjunct of
    # counselling+schedule inside ±200 never fired at doc29's real
    # distances): (1) a counselling/counseling token inside the span's
    # ±200 neighbourhood alone suffices — no schedule word required
    # beside it; (2) a counselling word plus a schedule/allotment/table
    # heading anywhere in the document head region (first
    # ``COUNSELLING_HEAD_CHARS`` chars) counts as schedule evidence for
    # the window, however many intervening rows separate heading and
    # date spans.
    #
    # Derivation v12 (docs 564/638): the abstained-``exam_name``
    # precondition was bypassed when the model emitted the counselling
    # title itself AS ``exam_name`` ("…Counselling (3rd Round)…"), so the
    # schedule dates reached the verifier. Prong (2) — the head heading —
    # now fires regardless of the ``exam_name`` outcome: a counselling-
    # schedule head is schedule evidence for the whole window. Prong (1)
    # keeps its abstained gate (an exam genuinely named in a document that
    # merely mentions counselling near a genuine window still passes).
    if text:
        head = text[:COUNSELLING_HEAD_CHARS]
        head_counselling_schedule = (
            _COUNSELLING_WORD.search(head) is not None
            and _SCHEDULE_HEAD_WORD.search(head) is not None
        )
        # ``exam.fee`` joins the registration dates (derivation v10,
        # doc450): a counselling demand-draft amount quoted as the exam
        # fee (``रुपये 01 लाख का डिमांड ड्राफ्ट``) is a counselling fee,
        # never the exam fee. The scrutiny prong already covered
        # ``exam.fee`` in ``_quote_guard``; this closes the counselling
        # side.
        for predicate in (*_REGISTRATION_DATE_PREDICATES, "exam.fee"):
            entry = by_predicate.get(predicate)
            if entry is None or entry.name in guards or entry.resolution.match is None:
                continue
            match = entry.resolution.match
            neighbourhood = _span_neighbourhood(
                text, match.start, match.end, REGISTRATION_NEIGHBOURHOOD_CHARS
            )
            counselling_nearby = _COUNSELLING_WORD.search(neighbourhood)
            if exam_name_abstained and counselling_nearby:
                lo = max(0, match.start - REGISTRATION_NEIGHBOURHOOD_CHARS)
                tokens = [
                    (item.group(0), lo + item.start(), lo + item.end())
                    for item in _COUNSELLING_WORD.finditer(neighbourhood)
                ]
                guards[entry.name] = (
                    "counselling_schedule_without_exam_name",
                    "the extraction abstained exam_name and the span's "
                    "neighbourhood prints counselling wording; a "
                    "counselling schedule window is not exam registration (nor the exam fee)",
                    _evidence_for(entry.name, tokens),
                )
            elif head_counselling_schedule:
                tokens = [
                    (item.group(0), item.start(), item.end())
                    for item in _COUNSELLING_WORD.finditer(head)
                ]
                tokens.extend(
                    (item.group(0), item.start(), item.end())
                    for item in _SCHEDULE_HEAD_WORD.finditer(head)
                )
                detail = (
                    "the extraction abstained exam_name and the document "
                    "head prints a counselling-schedule heading; a "
                    "counselling schedule window is not exam registration (nor the exam fee)"
                    if exam_name_abstained
                    else "the document head prints a counselling-schedule "
                    "heading; a counselling schedule window is not exam "
                    "registration (nor the exam fee), whatever window name "
                    "the extraction emitted"
                )
                guards[entry.name] = (
                    "counselling_schedule_without_exam_name",
                    detail,
                    _evidence_for(entry.name, tokens),
                )

    # Non-exam sibling suppression (derivation v14; docs 658/732/156):
    # the registry defines cycle_year / registration / sitting / fee /
    # requires_travel / state as THE NAMED EXAM's facts. When the
    # extraction itself abstained ``exam_name`` (or guard-rejected it as
    # a non-exam title, e.g. a faculty title) AND the document head zone
    # prints a non-examination notice shape (guest-faculty, recruitment,
    # reappointment — the same head region as the counselling prong
    # above), no exam exists in this document for those predicates to
    # attach to: suppress EVERY sibling ``exam.*`` claim coded, never
    # just the dates (2736/2738/2739 doc658 cycle/registration claims and
    # 2745 doc732 reappointment claim verified "supported" because each
    # sibling span verified on its own). ``exam_name`` resolved is never
    # suppressed by this wording, and a failed ``exam_name`` with no
    # non-exam head wording is unaffected. Guards already recorded above
    # (state token, counselling) keep precedence for their predicates.
    exam_name_guard_rejected = any(
        entry.name == "exam_name"
        and entry.rejection is not None
        and entry.rejection.guard is not None
        for entry in resolved
    )
    if text and (exam_name_abstained or exam_name_guard_rejected):
        head = text[:COUNSELLING_HEAD_CHARS]
        head_tokens = [
            (item.group(0), item.start(), item.end())
            for item in _NON_EXAM_HEAD_WORDING.finditer(head)
        ]
        if head_tokens:
            how = (
                "abstained exam_name"
                if exam_name_abstained
                else "guard-rejected exam_name as a non-exam title"
            )
            detail = (
                f"the extraction {how} and the document head prints "
                "non-examination notice wording (recruitment / faculty / "
                "guest / reappointment); every exam.* predicate is the "
                "named exam's cycle/registration/sitting/fee/state, and "
                "no exam is named in this document"
            )
            for predicate, entry in by_predicate.items():
                if (
                    (predicate.startswith("exam.") or predicate.startswith("exam_"))
                    and entry.name != "exam_name"
                    and entry.name not in guards
                ):
                    guards[entry.name] = (
                        "non_exam_document",
                        detail,
                        _evidence_for(entry.name, head_tokens),
                    )
    return guards


def _build_claim(  # noqa: PLR0913 - explicit gates are clearer than a bag of state
    entry: _ResolvedField,
    *,
    context: dict[str, JsonScalar],
    bands: Bands,
    extraction_id: int,
    entity_id: int,
    observed_at: datetime | None,
    resolved: list[_ResolvedField],
    section_source: str | None = None,
) -> Rejection | ClaimCreate:
    match = entry.resolution.match
    if match is None or entry.derived is None:
        return Rejection(
            field=entry.name,
            predicate=entry.spec.predicate,
            reason="unresolved_span",
            detail="no resolved span to derive a value from",
            quote=entry.extracted.quote,
        )
    spec = entry.spec
    value = entry.derived.value
    unit = entry.derived.unit

    if spec.unit_required and unit is None and spec.unit_kind not in {"date", "text", "boolean"}:
        return Rejection(
            field=entry.name,
            predicate=spec.predicate,
            reason="missing_period" if spec.period_required else "unparseable_unit",
            detail="quantity has no unit derivable from its span",
            quote=entry.quote,
        )
    if spec.period_required and entry.derived.period is None:
        source = (
            f" and its {spec.period_source!r} sibling states none" if spec.period_source else ""
        )
        return Rejection(
            field=entry.name,
            predicate=spec.predicate,
            reason="missing_period",
            detail=(
                "money span states no period (per month / per year / per semester)"
                f"{source}; unusable without one"
            ),
            quote=entry.quote,
        )
    if unit is not None and spec.unit_kind == "money" and unit not in bands.currencies:
        return Rejection(
            field=entry.name,
            predicate=spec.predicate,
            reason="unparseable_unit",
            detail=f"currency {unit!r} is not in the configured currency vocabulary",
            quote=entry.quote,
        )

    # ARCH-10/CR-09 value-in-span: a row-scoped numeric value is parsed from
    # the row's value cell, which ``_value_cell_for`` may have picked by its
    # last-numeric fallback. The published span must contain that cell AS A
    # WHOLE TOKEN (``_value_occurs_as_token``) — a number absent from its own
    # quote, or present only inside a longer token (``20`` inside ``1200``),
    # is not evidence (invariant 3). The same containment validates the
    # ``value_quote`` stamped below.
    value_span_text = _value_span_text(entry)
    if (
        spec.unit_kind in _NUMERIC_UNIT_KINDS
        and value_span_text != match.quote
        and not _value_occurs_as_token(value_span_text, match.quote)
    ):
        return Rejection(
            field=entry.name,
            predicate=spec.predicate,
            reason="value_cell_outside_span",
            detail=(
                f"value cell {value_span_text!r} does not occur as a whole "
                f"token inside the published span {match.quote!r}; refusing "
                "to publish a value absent from its own quote"
            ),
            quote=entry.quote,
        )

    qualifier: dict[str, Any] = dict(context)
    qualifier["disambiguation"] = entry.resolution.disambiguation
    if spec.predicate == "exam.state":
        # Reaching _build_claim means the deterministic exam.state guard
        # passed (a guard-rejected entry never builds a claim). Stamp it:
        # the guard is the ratified decider, so the verifier must not flip
        # this claim through its wrong_field repair path.
        qualifier["exam_state_guard"] = "passed"
    if entry.derived_from:
        # The model supplied no quote for this field; the span is a sibling's
        # verbatim text and the value is a deterministic parse of it.
        qualifier["derived_from"] = entry.derived_from
    if entry.rerouted_from:
        # The fact was quoted for another predicate but belongs to this one:
        # the source predicate travels with the claim, never silently dropped.
        qualifier["rerouted_from"] = entry.rerouted_from
    if entry.derived.polarity is not None:
        # A printed yes/no answer is a value: record which way it reads so a
        # negative accreditation stays queryable instead of becoming UNKNOWN.
        qualifier["recognition_polarity"] = "positive" if entry.derived.polarity else "negative"
    if entry.resolution.scope is not None:
        qualifier["resolution_scope"] = entry.resolution.scope
    if entry.resolution.page_no is not None:
        qualifier["scope_page_no"] = entry.resolution.page_no
    if entry.resolution.scope_span is not None:
        qualifier["scope_char_start"], qualifier["scope_char_end"] = entry.resolution.scope_span
    if entry.resolution.scope_label:
        qualifier["section_heading"] = entry.resolution.scope_label
    if entry.resolution.scope == "section":
        # W8: the qualifier records the outline breadcrumb (root→leaf, leaf
        # last) and which extractor produced the bounds that resolved this
        # rung — outline tree, or the flat W7 heuristic when the document has
        # no tree. Structured metadata, never document text.
        if entry.resolution.scope_path:
            qualifier["section_path"] = list(entry.resolution.scope_path)
        if section_source:
            qualifier["section_source"] = section_source
    if entry.resolution.context_quote:
        qualifier["context_quote"] = entry.resolution.context_quote
    if entry.resolution.context_span is not None:
        qualifier["context_char_start"], qualifier["context_char_end"] = (
            entry.resolution.context_span
        )
    if entry.resolution.context_unmatched:
        qualifier["context_unmatched"] = True
    if entry.resolution.tie_break:
        qualifier["window_tie_break"] = entry.resolution.tie_break
    if entry.resolution.row is not None:
        qualifier["row"] = entry.resolution.row.as_dict()
    if entry.resolution.row_span is not None:
        qualifier["row_char_start"], qualifier["row_char_end"] = entry.resolution.row_span
    if entry.resolution.header_span is not None:
        # Verify-phase1 Fix 3: the header row's span travels so the
        # verifier's seed window can widen to cover label↔value
        # association in interleaved tables.
        qualifier["row_header_char_start"], qualifier["row_header_char_end"] = (
            entry.resolution.header_span
        )
    if entry.institution is not None:
        # Row-level institution attribution: a multi-college matrix prints many
        # institutions under one document entity, so the claim records the
        # institution its row belongs to (and never the document title).
        qualifier["institution"] = entry.institution.name
        qualifier["institution_source"] = entry.institution.source
        if entry.institution.span is not None:
            qualifier["institution_char_start"], qualifier["institution_char_end"] = (
                entry.institution.span
            )
    value_text = _value_span_text(entry)
    if value_text and value_text != match.quote:
        qualifier["value_quote"] = value_text
    if spec.is_rate:
        denominator = _denominator_lookup(entry, resolved)
        if denominator is None:
            return Rejection(
                field=entry.name,
                predicate=spec.predicate,
                reason="missing_denominator",
                detail=(
                    "rate has no denominator in its qualifier; the denominator must be "
                    f"extracted from the same document (expected {spec.denominator_field!r})"
                ),
                quote=entry.quote,
            )
        qualifier["denominator"] = _as_claim_value(denominator)
        qualifier["numerator"] = value

    if spec.unit_kind in _NUMERIC_UNIT_KINDS:
        # How a count/duration was read from prose: the printed words, the
        # span's own unit and any deterministic conversion stay on the claim
        # ("4 years" materialises as 48 months with both facts).
        if entry.derived.number_words is not None:
            qualifier["number_words"] = entry.derived.number_words
        if entry.derived.printed_unit is not None:
            qualifier["printed_unit"] = entry.derived.printed_unit
        if entry.derived.unit_conversion is not None:
            qualifier["unit_conversion"] = entry.derived.unit_conversion
        if entry.derived.duration_basis is not None:
            qualifier["duration_basis"] = entry.derived.duration_basis

    band = bands.band(spec.predicate)
    if (
        band is not None
        and isinstance(value, int | float)
        and not isinstance(value, bool)
        and not band.contains(float(value))
    ):
        return Rejection(
            field=entry.name,
            predicate=spec.predicate,
            reason="out_of_band",
            detail=(
                f"value {value} is outside the plausibility band "
                f"[{band.minimum}, {band.maximum}] for {spec.predicate}"
            ),
            quote=entry.quote,
        )

    if spec.unit_kind == "money":
        qualifier["period"] = entry.derived.period
        if entry.derived.period_from is not None:
            qualifier["period_source"] = entry.derived.period_from
            if entry.derived.period_token is not None:
                qualifier["period_token"] = entry.derived.period_token
                qualifier["period_token_char_start"] = entry.derived.period_token_start
                qualifier["period_token_char_end"] = entry.derived.period_token_end
        if entry.derived.currency_from not in (None, "span"):
            qualifier["currency_source"] = entry.derived.currency_from
            if entry.derived.currency_token is not None:
                qualifier["currency_token"] = entry.derived.currency_token
                qualifier["currency_token_char_start"] = entry.derived.currency_token_start
                qualifier["currency_token_char_end"] = entry.derived.currency_token_end
        if entry.derived.magnitude is not None:
            qualifier["magnitude"] = entry.derived.magnitude
            if entry.derived.magnitude_text:
                qualifier["magnitude_text"] = entry.derived.magnitude_text
        qualifier["as_of"] = observed_at.date().isoformat() if observed_at is not None else None
    if spec.unit_kind == "date":
        # Precision and the printed token are claim metadata, never evidence
        # substitutions: a month-only window stays month precision and every
        # deadline keeps its original printed form beside the parsed value.
        qualifier["precision"] = entry.derived.precision
        qualifier["date_text"] = entry.derived.date_text
        if entry.derived.precision == "day" and isinstance(value, str) and "T" in value:
            qualifier["tz"] = "Asia/Kolkata"

    if spec.predicate in RECOGNITION_PREDICATES:
        # One vocabulary for every consumer: the printed wording stays in the
        # qualifier (raw_value), the value becomes what the score transform can
        # read. An unreadable wording keeps its raw value: the transform then
        # refuses it explicitly instead of a silent zero.
        parsed = parse_recognition_value(value)
        if qualifier.get("recognition_polarity") == "negative" and parsed.kind == "recognised":
            parsed = replace(parsed, kind="unrecognised", value="unrecognised")
        if parsed.kind != "unknown":
            qualifier.update(parsed.as_qualifier())
            value = parsed.value

    confidence = entry.confidence * match.penalty
    confidence = max(0.0, min(1.0, confidence))
    return ClaimCreate(
        extraction_id=extraction_id,
        entity_id=entity_id,
        predicate=spec.predicate,
        value=value,
        unit=unit,
        qualifier=qualifier or None,
        quote=match.quote,
        char_start=match.start,
        char_end=match.end,
        confidence=round(confidence, 4),
        observed_at=observed_at,
        method="derived" if entry.derived_from else "extracted",
    )


def _denominator_lookup(entry: _ResolvedField, resolved: list[_ResolvedField]) -> float | None:
    """Find the sibling field that supplies a rate's denominator."""
    field_name = entry.spec.denominator_field
    if not field_name:
        return None
    for sibling in resolved:
        if sibling.name != field_name or sibling.derived is None:
            continue
        number = sibling.derived.value
        if isinstance(number, bool) or not isinstance(number, int | float):
            return None
        return float(number) if number > 0 else None
    return None
