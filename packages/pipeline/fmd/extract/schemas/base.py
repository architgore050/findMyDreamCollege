"""Shared guided-JSON field shape and family registry (brief §9).

Extraction is **quote-first**. The model emits only what it can copy: a verbatim
``quote``, a ``confidence`` and (when the field is null) a short
``reason_if_null`` plus an optional structured ``abstain`` flag. It never emits
numbers, units or character offsets: models
reliably identify the relevant text but reliably fail to reproduce exact span
boundaries, so offsets and values are computed deterministically in
:mod:`fmd.extract.validate` from the resolved span. A published number therefore
always has a source span, and the span is never a model guess.

Predicate names live here (not in prompt strings) so the review console, scoring
and the web app can agree on a vocabulary.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

JsonScalar = str | int | float | bool

#: Why a field is empty. The four codes are deliberately distinct: ``not_in_source``
#: is a source gap, ``not_visible`` a conversion/window gap, ``not_requested`` an
#: out-of-scope document, and ``extraction_failed`` a prompt/model gap. A silent
#: null (no flag) is the legacy shape and stays countable as "unflagged".
AbstainReason = Literal["not_in_source", "not_visible", "not_requested", "extraction_failed"]

UnitKind = Literal[
    "money",
    "currency",
    "count",
    "hours",
    "months",
    "years",
    "percent",
    "date",
    "text",
    "grade",
    "boolean",
]
Period = Literal["one_time", "per_year", "per_month", "per_semester"]


class AbstainFlag(BaseModel):
    """Structured reason a field is empty (metadata, never evidence).

    ``reason_code`` separates the three different meanings a null currently
    conflates: the source never says it, the text was not readable in the
    window, or the document kind does not carry the field. ``extraction_failed``
    is the fourth case: the model saw the information but could not turn it
    into one exact quote. ``field`` is filled deterministically by the pipeline
    from the outer field key; the model is never asked to repeat it.
    ``pages_examined`` is the page list the model actually inspected, when the
    document prints page markers.
    """

    model_config = ConfigDict(extra="forbid")

    field: str | None = None
    reason_code: AbstainReason
    reason_text: str | None = None
    pages_examined: list[int] | None = None


class ExtractedField(BaseModel):
    """One guided-JSON field. ``null`` means "the document did not say".

    ``quote`` is the evidence and the *only* place a value may come from;
    ``char_start``/``char_end`` are deliberately absent so the model cannot
    fabricate a boundary. ``reason_if_null`` is review-console metadata and is
    never treated as evidence. ``abstain`` refines a null with a structured
    reason code (see :class:`AbstainFlag`); it is metadata too and never
    becomes a value, a unit or a claim.

    ``context`` is the optional **row identifier**: the row label, column
    header or institute name a table cell belongs to. A table repeats the same
    label and the same number on many rows, so a quote alone is not a location.
    ``quote`` must contain the value and ``context`` must contain the row
    identifier; together they must identify exactly one location. ``context``
    is never evidence for a value — it only disambiguates a span.
    """

    model_config = ConfigDict(extra="forbid")

    quote: str | None = None
    context: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    reason_if_null: str | None = None
    abstain: AbstainFlag | None = None


@dataclass(frozen=True)
class FieldSpec:
    """Structural facts about a field that validation needs.

    ``unit_kind`` selects the deterministic parser that derives the value and
    unit from the resolved span. ``is_rate`` requires a denominator in the claim
    qualifier; ``denominator_field`` names the sibling field that supplies it.
    ``period_required`` marks a field whose printed period must come from the
    span itself (a salary without "per month"/"per annum" is UNKNOWN).
    ``period_source`` names the sibling field whose *text* value supplies the
    period when the span does not print one (a document-level ``fee.period`` or
    ``placement.salary_period`` claim): the money claim still carries the
    period on its own qualifier, but the value is quoted evidence from the same
    document, never a default.
    ``value_pattern`` optionally narrows a free-text span to the meaningful
    phrase (still a verbatim substring of the resolved span).
    ``aggregate`` marks a document-scoped aggregate (a printed total rather
    than one row's value): validation refuses it when the table spans several
    institutions and the row it came from cannot be attributed to one.
    ``quote_requires`` and ``quote_rejects`` are content guards on the resolved
    quote: the field's own vocabulary must appear in the quote (or in the
    row/column label locating it), and a measured wrong-field shape must never
    appear. They are deterministic backstops for the prompt, not a second
    prompt: a quote that fails them is rejected at extraction instead of
    travelling to the verifier. ``value_neutral`` marks a field whose value is
    the same at every occurrence of the quote (a document-level period sibling
    such as ``salary_period``): an ambiguous quote is then resolved by the scope
    ladder and recorded as ``value_neutral`` instead of rejected.
    ``reroute_to`` names the predicate that owns the resolved quote when the
    predicate registry marks this field's quote as another predicate's scope
    (an institution accreditation quoted in a programme-recognition slot): the
    claim is re-attributed, with the source predicate recorded, instead of
    being rejected downstream. ``grade_reroute_to`` names the predicate that
    owns a bare grade token resolved in this slot (a NAAC grade quoted as an
    institution recognition status): the claim is re-attributed the same way,
    because a grade is academic quality, not a recognition status.
    ``records_polarity`` records whether a text span
    states a yes/no answer on the claim qualifier, so a printed negative
    accreditation answer stays a value instead of becoming UNKNOWN.
    """

    predicate: str
    unit_required: bool = False
    unit_kind: UnitKind | None = None
    is_rate: bool = False
    denominator_field: str | None = None
    period: Period | None = None
    period_required: bool = False
    period_source: str | None = None
    value_pattern: str | None = None
    context: bool = False
    aggregate: bool = False
    quote_requires: str | None = None
    quote_rejects: tuple[str, ...] = ()
    value_neutral: bool = False
    reroute_to: str | None = None
    #: Predicate that owns a *bare grade* resolved in this slot (``A``/``A+``/
    #: ``B++``): a grade is academic quality, not a recognition status. Unlike
    #: ``reroute_to`` this needs no registry reject pattern -- the derived value
    #: being nothing but a grade token is the measured shape.
    grade_reroute_to: str | None = None
    records_polarity: bool = False


class FamilyDocument(BaseModel):
    """Base class for a document family's guided-JSON response."""

    model_config = ConfigDict(extra="forbid")

    FAMILY: ClassVar[str] = ""
    SPECS: ClassVar[dict[str, FieldSpec]] = {}
    CONTEXT_FIELDS: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)  # type: ignore[arg-type]
        if not cls.FAMILY:
            raise ValueError(f"{cls.__name__} must declare FAMILY")
        cls.CONTEXT_FIELDS = tuple(name for name, spec in cls.SPECS.items() if spec.context)

    @classmethod
    def validate_schema(cls) -> None:
        """Cheap integrity check; call once after the model class is built."""
        declared = set(cls.model_fields)
        specified = set(cls.SPECS)
        if declared != specified:
            raise ValueError(
                f"{cls.FAMILY}: SPECS and model fields disagree: "
                f"missing specs={sorted(declared - specified)}, "
                f"stale specs={sorted(specified - declared)}"
            )
        for name, spec in cls.SPECS.items():
            if spec.denominator_field is not None and spec.denominator_field not in cls.SPECS:
                raise ValueError(
                    f"{cls.FAMILY}.{name}: unknown denominator_field {spec.denominator_field!r}"
                )
            if spec.period_source is not None and spec.period_source not in cls.SPECS:
                raise ValueError(
                    f"{cls.FAMILY}.{name}: unknown period_source {spec.period_source!r}"
                )

    @classmethod
    def schema_version(cls) -> str:
        """Content-addressed version of this family's schema (producer stamp).

        The digest covers every ``FieldSpec`` attribute plus the field set, so
        it changes if and only if the schema changes -- a predicate rename, a
        unit/guard tweak, an added field -- and comment-only edits do not move
        it. No manual bump can be forgotten: the stamp stored on an extraction
        row always names the exact specs that produced it, which is what lets
        downstream reuse-vs-refresh decisions tell whether an old row was
        produced by current code.
        """
        payload = {
            "family": cls.FAMILY,
            "fields": {name: asdict(spec) for name, spec in sorted(cls.SPECS.items())},
            "context_fields": list(cls.CONTEXT_FIELDS),
            "model_fields": sorted(cls.model_fields),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def fields(self) -> Iterator[tuple[str, FieldSpec, ExtractedField | None]]:
        for name, spec in self.SPECS.items():
            yield name, spec, getattr(self, name)
