"""Materialise programme rows from verified claims (pure, deterministic).

This is the link scoring was missing: claims existed but nothing owned them, so
``programmes`` stayed empty and no row could be ranked. The rules here are the
whole contract:

* only claims that are **verified** (``verification_status == 'supported'``),
  not superseded, and not ``method='modelled'`` become programme attributes;
* a claim is attached to the programme named by the *same institution's*
  ``*.programme_name`` claim — programme name is the grouping key;
* every attribute records the claim id that produced it (``field_sources``);
* institution-scoped recognition (UGC ``2(f)``/``12B``, NAAC grade) is
  inherited by every programme of that institution: it describes the institute
  the hard filter judges, not one programme, and the claim id is kept;
* no claim ⇒ the column stays ``NULL`` and the map has no entry. Seats and
  duration are never backfilled from a default;
* names are collapsed through ER normalisation plus a registry-declared alias
  table (``params.programme_mapping.name_aliases``); members of a declared
  ``synonym_groups`` group are the same programme at one institution and are
  folded into the best-backed draft (audited, never silently dropped). Every
  other similar pair is *adjudicated* too: the same credential and subject
  identity merges it, anything else keeps both drafts and clears the
  heuristic flag (audited either way) - a review flag is a decision waiting to
  be made, never a permanent queue;
* a name that is a document heading ("Syllabus ...", "Curriculum ...",
  "Regulations ...", "Prospectus ...") is the booklet a claim was read from,
  not a programme: the claim is refused with its reason and no row is made.

Nothing here reads the network, the database or a clock. The orchestration
stage in :mod:`fmd.orchestrate.ingest` owns persistence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from typing import Any

from fmd.er.normalise import normalise_name
from fmd.programmes.normalise import document_title_token, strip_row_numbering
from fmd.programmes.taxonomy import SCOPE_UNCERTAIN_REASON, ScopeDecision
from fmd.recognition import parse_recognition_value, recognition_grade, recognition_predicate

#: Predicate vocabulary is data. The defaults mirror the committed registry so
#: offline tests and one-off scripts work without a config dir; production
#: always reads ``params.programme_mapping`` from the institution-site source.
#: ``seats.intake`` (and its declared ``seats.sanctioned`` alias) is the
#: wave-2 seat-matrix predicate for the sanctioned-seats field: a per-programme
#: row value. ``seats.total`` is the aggregate vocabulary (a printed Total row
#: or institution-wide figure) and is deliberately NOT consumed as an intake:
#: an aggregate across programmes/institutions must never be written into one
#: programme's ``seats`` column. It is *reported* — every aggregate claim is
#: refused with reason ``seats_total_aggregate_not_programme_intake`` so an
#: auditor can see the value was read and deliberately discarded (the claim
#: itself stays in ``claims``; the evidence is not lost). ``seats.admitted``
#: is a filled-count demand signal and is never treated as intake. Both
#: ``seats.intake``/``seats.sanctioned`` and ``seats.duration_months`` are
#: consumed when present and never invented. Semesters are still not converted
#: to months.
DEFAULT_PROGRAMME_MAPPING: dict[str, Any] = {
    "name_predicates": [
        "curriculum.programme_name",
        "seats.programme_name",
        "accreditation.programme_name",
    ],
    "duration_month_predicates": [
        "curriculum.duration_months",
        "seats.duration_months",
    ],
    "internship_month_predicates": ["curriculum.internship_months"],
    "seats_predicates": ["seats.intake", "seats.sanctioned"],
    # Aggregate vocabulary: reported as refused, never written into a row.
    "aggregate_seats_predicates": ["seats.total"],
    "medium_predicates": ["curriculum.medium", "programme.medium"],
    "affiliated_university_predicates": [
        "curriculum.affiliated_university",
        "accreditation.affiliated_university",
    ],
    "recognition_predicates": ["accreditation.recognition_status", "recognition.status"],
    # Institution-scoped recognition evidence. It describes the institution
    # that runs the programme, so every programme of that institution inherits
    # it (the hard filter asks whether the *institute* is recognised). It is
    # read from the entity's claims, never from the programme-attributable
    # subset: an institution fact carries no programme qualifier. A NAAC grade
    # is accreditation evidence - NAAC accredits only recognised institutions -
    # and the grade itself is scored separately by the naac_grade transform.
    "institution_recognition_predicates": [
        "accreditation.institution_recognition_status",
        "accreditation.naac_grade",
    ],
    # A credential is only asserted from the printed name; no match is
    # UNKNOWN, never a silent bachelor's `degree`. Postgraduate is matched
    # first because "Post Graduate Diploma" is both.
    "credential_default": "unknown",
    "credential_rules": [
        {
            "level": "postgraduate",
            "terms": [
                "master",
                "m sc",
                "msc",
                "m voc",
                "mvoc",
                "post graduate",
                "postgraduate",
                "m phil",
                "mphil",
                "ph d",
                "phd",
            ],
        },
        {"level": "certificate", "terms": ["certificate"]},
        {"level": "diploma", "terms": ["diploma", "dmlt"]},
        {"level": "lateral_entry", "terms": ["lateral entry", "lateral"]},
        {
            "level": "degree",
            "terms": [
                "bachelor",
                "b sc",
                "bsc",
                "b mls",
                "bmls",
                "b mlt",
                "bmlt",
                "degree",
            ],
        },
    ],
    "recognition_values": {
        "recognised": ["recognised", "recognized"],
        "conditional": ["conditional", "provisional"],
        "unrecognised": [
            "unrecognised",
            "unrecognized",
            "not recognised",
            "not recognized",
            "not approved",
        ],
    },
    # MLT/MLS is a domain vocabulary, not a country/field branch. Aliases are
    # intentionally conservative: MLT and MLS share several words, so they are
    # distinct canonical keys; only the declared synonym group below collapses
    # them, and any other similar pair stays in review.
    "name_aliases": [
        {
            "key": "bsc mlt",
            "label": "B.Sc. Medical Laboratory Technology",
            "aliases": [
                "B.Sc. MLT",
                "BSc MLT",
                "B.Sc. Medical Laboratory Technology",
                "BSc Medical Laboratory Technology",
                "Bachelor of Medical Laboratory Technology",
                "Bachelor of Medical Laboratory Technology (BMLT)",
                "BMLT",
            ],
        },
        {
            "key": "bsc mls",
            "label": "Bachelor of Medical Laboratory Sciences",
            "aliases": [
                "Bachelor of Medical Laboratory Sciences",
                "Bachelor of Medical Laboratory Sciences (B.MLS)",
                "Bachelor of Medical Laboratory Sciences(B.MLS)",
                "B.Sc. Medical Laboratory Science",
                "BSc Medical Laboratory Science",
                "B.Sc. MLS",
                "B.MLS",
                "BMLS",
            ],
        },
        {
            "key": "dmlt",
            "label": "Diploma in Medical Laboratory Technology",
            "aliases": [
                "DMLT",
                "Diploma in Medical Laboratory Technology",
                "Diploma in Medical Laboratory Technician",
            ],
        },
    ],
    # Canonical-name groups: members are the SAME programme at one institution
    # (BMLS and B.Sc. MLT are synonyms of the bachelor's laboratory-technology
    # credential). Materialisation keeps one draft per (institution, group) and
    # records the folded name in the plan. Only declared members ever merge;
    # similar-but-undeclared names stay in review.
    "synonym_groups": [
        {
            "key": "bachelor_medical_laboratory",
            "members": ["bsc mlt", "bsc mls"],
        },
    ],
}


#: Reason recorded for every aggregate ``seats.total`` claim: the value was
#: read and deliberately discarded, never written into a per-programme row.
#: The claim itself stays in ``claims`` (append-only evidence is never lost);
#: this entry makes the discard auditable.
AGGREGATE_SEATS_REFUSED = "seats_total_aggregate_not_programme_intake"

#: Reason recorded when a ``*.programme_name`` claim is a document heading
#: (syllabus/curriculum/regulations/prospectus) rather than a programme. The
#: claim is refused before grouping, so the booklet never becomes a programme
#: row; the claim itself stays in ``claims``.
DOCUMENT_TITLE_REFUSED = "document_title_not_programme_name"

#: Materialised attribute fields, in the order a reviewer reads them. The
#: aggregate is listed because *evidence* for it may exist — it is reported,
#: never stored on the row.
ATTRIBUTE_FIELDS: tuple[str, ...] = (
    "name",
    "credential_level",
    "seats",
    "seats_total_aggregate",
    "duration_months",
    "internship_months",
)


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _clean(value: Any) -> str | None:
    text = _text(value)
    return text or None


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


@dataclass(frozen=True)
class NameMatch:
    """How one programme name normalises and whether an alias proved it."""

    raw: str
    key: str
    label: str
    matched_alias: bool


@dataclass(frozen=True)
class ProgrammeMapping:
    name_predicates: tuple[str, ...]
    duration_month_predicates: tuple[str, ...]
    internship_month_predicates: tuple[str, ...]
    seats_predicates: tuple[str, ...]
    aggregate_seats_predicates: tuple[str, ...]
    medium_predicates: tuple[str, ...]
    affiliated_university_predicates: tuple[str, ...]
    recognition_predicates: tuple[str, ...]
    institution_recognition_predicates: tuple[str, ...]
    credential_default: str
    credential_rules: tuple[tuple[str, tuple[str, ...]], ...]
    recognition_values: Mapping[str, tuple[str, ...]]
    aliases: Mapping[str, tuple[str, str]]  # normalised alias -> (key, label)
    #: (group key, member canonical keys): members name one programme.
    synonym_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def synonym_group(self, key: str) -> str | None:
        """The declared synonym group a canonical name belongs to, if any."""
        for group, members in self.synonym_groups:
            if key in members:
                return group
        return None

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | None) -> ProgrammeMapping:
        block = (params or {}).get("programme_mapping")
        raw = dict(DEFAULT_PROGRAMME_MAPPING)
        if isinstance(block, Mapping):
            for key, value in block.items():
                if (
                    key
                    in {
                        "name_aliases",
                        "credential_rules",
                        "recognition_values",
                        "synonym_groups",
                    }
                    or value is not None
                ):
                    raw[key] = value
        aliases = _alias_index(raw.get("name_aliases") or ())
        rules: list[tuple[str, tuple[str, ...]]] = []
        for rule in raw.get("credential_rules") or ():
            if not isinstance(rule, Mapping):
                continue
            level = _text(rule.get("level"))
            terms = tuple(
                _text(term).casefold() for term in (rule.get("terms") or ()) if _text(term)
            )
            if level and terms:
                rules.append((level, terms))
        recognition: dict[str, tuple[str, ...]] = {}
        for status, values in (raw.get("recognition_values") or {}).items():
            recognition[str(status)] = tuple(_text(value).casefold() for value in values or ())
        synonym_groups: list[tuple[str, tuple[str, ...]]] = []
        grouped: set[str] = set()
        for entry in raw.get("synonym_groups") or ():
            if not isinstance(entry, Mapping):
                continue
            group = _text(entry.get("key")).casefold()
            members = tuple(
                dict.fromkeys(
                    _text(member).casefold()
                    for member in (entry.get("members") or ())
                    if _text(member)
                )
            )
            if not group or len(members) < 2:
                continue
            overlap = grouped.intersection(members)
            if overlap:
                raise ValueError(
                    f"programme_mapping.synonym_groups: {sorted(overlap)} declared in more "
                    "than one group"
                )
            grouped.update(members)
            synonym_groups.append((group, members))
        return cls(
            name_predicates=_tuple(raw.get("name_predicates")),
            duration_month_predicates=_tuple(raw.get("duration_month_predicates")),
            internship_month_predicates=_tuple(raw.get("internship_month_predicates")),
            seats_predicates=_tuple(raw.get("seats_predicates")),
            aggregate_seats_predicates=_tuple(raw.get("aggregate_seats_predicates")),
            medium_predicates=_tuple(raw.get("medium_predicates")),
            affiliated_university_predicates=_tuple(raw.get("affiliated_university_predicates")),
            recognition_predicates=_tuple(raw.get("recognition_predicates")),
            institution_recognition_predicates=_tuple(
                raw.get("institution_recognition_predicates")
            ),
            credential_default=_text(raw.get("credential_default")) or "unknown",
            credential_rules=tuple(rules),
            recognition_values=recognition,
            aliases=aliases,
            synonym_groups=tuple(synonym_groups),
        )

    @classmethod
    def from_source(cls, source: Any) -> ProgrammeMapping:
        from fmd.discover.base import params_from_source

        return cls.from_params(params_from_source(source))


def _tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in (value or ()) if str(item).strip())


# --------------------------------------------------------------------- naming

_PARENTHETICAL = re.compile(r"\(([^()]*)\)")


def _fold_plural(token: str) -> str:
    """One deterministic singular form of a token, for alias lookup only.

    Programme names print the same credential as "Science" or "Sciences"; the
    alias table declares one spelling and the fold lets the other reach it.
    The fold is never used as a grouping key by itself, so a wrong stem can
    only fail to match an alias, never merge two names.
    """
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("ches", "shes", "xes", "zes", "ses")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _folded_key(key: str) -> str:
    return " ".join(_fold_plural(token) for token in key.split())


def _alias_index(entries: Iterable[Any]) -> dict[str, tuple[str, str]]:
    """normalised spelling (and its singular fold) -> ``(canonical key, label)``.

    A folded spelling that would name two different canonical keys is ambiguous
    and is dropped: variant matching may never merge two declared programmes.
    """
    candidates: dict[str, dict[str, str]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        key = _text(entry.get("key")).casefold()
        label = _text(entry.get("label")) or key
        if not key:
            continue
        for name in [entry.get("label"), *(entry.get("aliases") or ())]:
            if not _text(name):
                continue
            normalised = normalise_name(_text(name)).text
            for variant in dict.fromkeys((normalised, _folded_key(normalised))):
                if variant:
                    candidates.setdefault(variant, {}).setdefault(key, label)
    index: dict[str, tuple[str, str]] = {}
    for variant, by_key in candidates.items():
        if len(by_key) == 1:
            key, label = next(iter(by_key.items()))
            index[variant] = (key, label)
    return index


def _alias_match(key: str, aliases: Mapping[str, tuple[str, str]]) -> tuple[str, str] | None:
    """Resolve a normalised name through the alias table and its plural fold."""
    for variant in dict.fromkeys((key, _folded_key(key))):
        match = aliases.get(variant)
        if match is not None:
            return match
    return None


def _parenthetical_alias(name: str, mapping: ProgrammeMapping) -> tuple[str, str] | None:
    """Resolve a credential abbreviation printed in parentheses.

    ``"Bachelor of Medical Laboratory Science (B.MLS)"`` states its credential
    twice; the abbreviation is registry vocabulary exactly like the long form.
    It is only trusted when the surrounding name does not assert a different
    credential (a Master's name is never relabelled a bachelor's by ``(B.MLS)``).
    """
    outer_level = credential_level_for(name, mapping)
    for content in _PARENTHETICAL.findall(name):
        match = _alias_match(normalise_name(content).text, mapping.aliases)
        if match is None:
            continue
        inner_level = credential_level_for(match[0], mapping)
        if (
            outer_level != mapping.credential_default
            and inner_level != mapping.credential_default
            and outer_level != inner_level
        ):
            continue
        return match
    return None


def normalise_programme_name(name: str, mapping: ProgrammeMapping) -> NameMatch:
    """ER-normalise a programme name, then resolve it through the alias table.

    Leading row numbering (``"3. B.Sc. MLT"``) is stripped *before*
    normalisation: it is page furniture, not part of the name, and keeping it
    split one programme into two rows (the W9 defect measured on the operator
    DB). Exact aliases win; otherwise the singular fold and a parenthetical
    credential abbreviation are tried, in that order.
    """
    raw = _text(name)
    cleaned = strip_row_numbering(raw)
    normalised = normalise_name(cleaned).text
    alias = _alias_match(normalised, mapping.aliases)
    if alias is None:
        alias = _parenthetical_alias(cleaned, mapping)
    if alias is not None:
        key, label = alias
        return NameMatch(raw=raw, key=key, label=label, matched_alias=True)
    return NameMatch(raw=raw, key=normalised, label=raw, matched_alias=False)


def _tokens(key: str) -> frozenset[str]:
    return frozenset(token for token in key.split() if token)


def _credential_tokens(mapping: ProgrammeMapping) -> frozenset[str]:
    """Tokens that name a credential rather than a subject (registry-derived)."""
    tokens: set[str] = set()
    for _level, terms in mapping.credential_rules:
        for term in terms:
            tokens.update(normalise_name(term).text.split())
    return frozenset(tokens)


def names_are_similar(a: str, b: str, mapping: ProgrammeMapping) -> bool:
    """True when two *different* keys might name the same programme.

    Credential level is a first-class comparison: a bachelor's and a master's
    (or a B.Sc. and an M.Sc.) are different programmes however many words they
    share. Within one credential level only shared *subject* tokens count as
    evidence - two PG diplomas in different subjects are distinct programmes,
    not a duplicate.

    Deliberately conservative: it never merges, it only raises ``needs_review``.
    Equal keys are handled before this is called.
    """
    left, right = _tokens(a), _tokens(b)
    if not left or not right:
        return False
    level_a = credential_level_for(a, mapping)
    level_b = credential_level_for(b, mapping)
    unknown = mapping.credential_default
    if level_a != unknown and level_b != unknown and level_a != level_b:
        return False
    credentials = _credential_tokens(mapping)
    if not (left - credentials) & (right - credentials):
        # No shared subject word: only a near-identical spelling (MLT/MLS)
        # remains uncertainty worth a human look.
        return SequenceMatcher(None, a, b).ratio() >= 0.8
    shared = left & right
    if len(shared) >= 3:
        return True
    union = left | right
    if union and len(shared) / len(union) >= 0.6:
        return True
    # Short canonical keys ("bsc mlt" / "bsc mls") differ by one character while
    # naming adjacent qualifications: that is uncertainty, so flag, never merge.
    return SequenceMatcher(None, a, b).ratio() >= 0.8


def credential_level_for(name: str, mapping: ProgrammeMapping) -> str:
    """Classify the credential from the programme name using configured terms.

    Only word-boundary term matches count; when nothing matches the declared
    default is used and the caller records ``credential_level_defaulted``.
    """
    key = normalise_name(strip_row_numbering(name)).text
    padded = f" {key} "
    for level, terms in mapping.credential_rules:
        for term in terms:
            if f" {term} " in padded:
                return level
    return mapping.credential_default


def credential_was_defaulted(name: str, mapping: ProgrammeMapping) -> bool:
    key = normalise_name(strip_row_numbering(name)).text
    padded = f" {key} "
    return not any(
        f" {term} " in padded for _level, terms in mapping.credential_rules for term in terms
    )


# ------------------------------------------------------------------- values


def as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value >= 0 and value.is_integer() else None
    text = _text(value).replace(",", "")
    match = re.match(r"^(-?\d+)(?:\.0+)?$", text)
    if match is None:
        return None
    number = int(match.group(1))
    return number if number >= 0 else None


def as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = _text(value).replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _unit(claim: Any) -> str:
    return (str(_get(claim, "unit", "") or "")).strip().casefold()


@dataclass(frozen=True)
class ProgrammeDraft:
    """One programme row plus the claim id behind every set attribute."""

    institution_id: int
    name: str
    normalised_name: str
    credential_level: str
    source_family: str
    #: The name claim's verbatim value (numbering/decoration included) — what
    #: the classifier sees and what evidence quotes; ``name`` is the resolved
    #: label shown to users.
    raw_name: str | None = None
    duration_months: int | None = None
    internship_months: float | None = None
    seats: int | None = None
    medium: str | None = None
    affiliated_university_name: str | None = None
    affiliated_university_id: int | None = None
    recognition_status: str = "unknown"
    field_sources: Mapping[str, str] = field(default_factory=dict)
    needs_review: bool = False
    review_reasons: tuple[str, ...] = ()
    #: Three-tier scoping outcome (W9). No scoper ⇒ defaults: in scope with
    #: no decision recorded, exactly the pre-W9 behaviour.
    in_scope: bool = True
    scope_tier: str | None = None
    scope_reason: str | None = None
    scope_evidence: tuple[str, ...] = ()
    scope_model: str | None = None
    scope_prompt_version: str | None = None
    scope_cached: bool = False

    def with_affiliation(
        self, entity_id: int | None, *, review: str | None = None
    ) -> ProgrammeDraft:
        """Attach the resolved affiliating-university entity id.

        ``field_sources`` keeps the *claim id* that named the university; the
        resolved entity id is a separate fact and is never invented. An
        unresolvable name leaves both NULL and raises ``needs_review``.
        """
        reason = review
        if entity_id is None and self.affiliated_university_name:
            reason = "affiliated_university_unresolved"
        reasons = tuple(dict.fromkeys([*self.review_reasons, *([reason] if reason else [])]))
        return ProgrammeDraft(
            institution_id=self.institution_id,
            name=self.name,
            normalised_name=self.normalised_name,
            credential_level=self.credential_level,
            source_family=self.source_family,
            raw_name=self.raw_name,
            duration_months=self.duration_months,
            internship_months=self.internship_months,
            seats=self.seats,
            medium=self.medium,
            affiliated_university_name=self.affiliated_university_name,
            affiliated_university_id=entity_id,
            recognition_status=self.recognition_status,
            field_sources=dict(self.field_sources),
            needs_review=self.needs_review or reason is not None,
            review_reasons=reasons,
            in_scope=self.in_scope,
            scope_tier=self.scope_tier,
            scope_reason=self.scope_reason,
            scope_evidence=self.scope_evidence,
            scope_model=self.scope_model,
            scope_prompt_version=self.scope_prompt_version,
            scope_cached=self.scope_cached,
        )

    def with_scope(self, decision: ScopeDecision) -> ProgrammeDraft:
        """Apply one scoping decision (rule | semantic | manual).

        An ``uncertain`` decision excludes the row from the ranking AND raises
        ``needs_review`` with ``scope_uncertain`` — visible in the queue, never
        silently dropped. Other review reasons are preserved.
        """
        reasons = list(self.review_reasons)
        if decision.needs_review:
            reasons.append(SCOPE_UNCERTAIN_REASON)
        return replace(
            self,
            needs_review=self.needs_review or decision.needs_review,
            review_reasons=tuple(dict.fromkeys(reasons)),
            in_scope=decision.in_scope,
            scope_tier=decision.tier,
            scope_reason=decision.reason,
            scope_evidence=tuple(decision.evidence),
            scope_model=decision.model,
            scope_prompt_version=decision.prompt_version,
            scope_cached=decision.cached,
        )


def _eligible(claim: Any, mapping: ProgrammeMapping) -> bool:
    if str(_get(claim, "verification_status", "") or "") != "supported":
        return False
    if _get(claim, "superseded_by", None) is not None:
        return False
    if str(_get(claim, "method", "") or "") == "modelled":
        return False
    role = _get(claim, "document_role", None)
    if role in (None, "evidence"):
        return True
    # Institution-scoped recognition is an attribute of the institution, not
    # programme evidence, and a regulator directory (UGC university inventory,
    # NAAC accreditation status) is its authoritative source even though the
    # document role is inventory. Every other filter still applies and the
    # claim keeps its exact span in that document (invariant 3). Navigation is
    # still refused: a page to follow is never a fact.
    return role == "inventory" and (
        str(_get(claim, "predicate", "") or "") in mapping.institution_recognition_predicates
    )


def _sort_key(claim: Any) -> tuple[float, int]:
    """Highest confidence wins; claim id breaks ties so the choice is stable."""
    confidence = _get(claim, "confidence", 0.0) or 0.0
    return (float(confidence), int(_get(claim, "id", 0) or 0))


def _latest(claims: Sequence[Any], predicates: Iterable[str]) -> Any | None:
    """Newest supported claim for the first predicate that has one."""
    for predicate in predicates:
        matches = [claim for claim in claims if _get(claim, "predicate") == predicate]
        if matches:
            return max(matches, key=_sort_key)
    return None


def _normalise_recognition(claim: Any, mapping: ProgrammeMapping) -> str:
    """One recognition claim -> ``recognised | conditional | unrecognised | unknown``.

    The claim value may still be the regulator's raw wording (legacy rows):
    parse it into the same vocabulary first, exactly like the scorer does.
    A NAAC grade is not a recognition status: it is read as the grade it is
    (grade wording anywhere, a bare token when the value is only the token)
    and proves accreditation, because NAAC accredits only institutions that
    are already recognised. The grade itself is academic quality, scored by
    its own transform, never copied into this column. UNKNOWN is kept when
    nothing in the wording is recognisable.
    """
    value = _get(claim, "value")
    if recognition_grade(value) is not None:
        return "recognised"
    parsed = parse_recognition_value(value)
    text = _text(parsed.value).casefold()
    if not text:
        return "unknown"
    for status, values in mapping.recognition_values.items():
        if any(value_text == text for value_text in values):
            return status
    return "unknown"


def _best_recognition_claim(
    pools: Sequence[tuple[Sequence[Any], Iterable[str]]], mapping: ProgrammeMapping
) -> tuple[Any | None, Any | None]:
    """(best readable claim, best unreadable claim) across recognition pools.

    ``pools`` are ``(claims, predicates)`` pairs in priority order
    (programme-scoped wording before institution-wide). Recognition wording
    accumulates and a pool can be unreadable while a later pool still proves
    recognition, so an unreadable pool never ends the walk: it contributes its
    best claim as the fallback and the next pool is tried.

    Within and across pools a real recognition status outranks a NAAC grade:
    a grade is quality evidence, not a recognition status, and must never
    shadow the UGC ``2(f)``/``12B``/Section-III status an institution also
    prints. A grade is still readable when nothing better exists.

    The fallback keeps the highest-priority pool's best claim (confidence,
    then id) so an all-unreadable result is UNKNOWN with a reason that still
    names a real claim id, never a bare None.
    """
    fallback: Any | None = None
    grade: Any | None = None
    for claims, predicates in pools:
        for predicate in predicates:
            matches = sorted(
                (claim for claim in claims if _get(claim, "predicate") == predicate),
                key=_sort_key,
                reverse=True,
            )
            if not matches:
                continue
            if fallback is None:
                fallback = matches[0]
            for claim in matches:
                if recognition_grade(_get(claim, "value")) is not None:
                    if grade is None:
                        grade = claim
                    continue
                if _normalise_recognition(claim, mapping) != "unknown":
                    return claim, fallback
    return grade, fallback


def field_for_predicate_map(mapping: ProgrammeMapping) -> dict[str, str]:
    """Published attribute field -> the predicate kinds that may prove it.

    The inverse of the mapping's predicate lists: ``field_sources`` is keyed by
    predicate, reviewers read by field, and the CLI/list/inspect views need the
    bridge. ``credential_level`` is derived from the *name* claim, so a name
    predicate proves it too (recorded with the same claim id).
    """
    bridge: dict[str, str] = {}
    for predicate in mapping.name_predicates:
        bridge[predicate] = "name"
    for predicate in mapping.duration_month_predicates:
        bridge[predicate] = "duration_months"
    for predicate in mapping.internship_month_predicates:
        bridge[predicate] = "internship_months"
    for predicate in mapping.seats_predicates:
        bridge[predicate] = "seats"
    for predicate in mapping.medium_predicates:
        bridge[predicate] = "medium"
    for predicate in mapping.affiliated_university_predicates:
        bridge[predicate] = "affiliated_university"
    for predicate in (
        *mapping.recognition_predicates,
        *mapping.institution_recognition_predicates,
    ):
        bridge[predicate] = "recognition_status"
    for predicate in mapping.aggregate_seats_predicates:
        bridge[predicate] = "seats_total_aggregate"
    return bridge


def programme_drafts(
    claims: Iterable[Any],
    mapping: ProgrammeMapping,
    *,
    resolve_institution: Any | None = None,
    scoper: Any | None = None,
) -> tuple[list[ProgrammeDraft], list[dict[str, Any]]]:
    """Turn supported claims into drafts plus per-group rejections.

    ``claims`` may be claim records or mappings. ``document_role`` is optional;
    when present, anything other than ``evidence`` is refused, except an
    institution-scoped recognition claim from an ``inventory`` document (see
    ``_eligible``). ``scoper`` (the W9
    three-tier service) receives each draft's raw name, institution context
    and curriculum claims and returns the scope decision applied to the draft;
    without one, drafts keep the pre-W9 defaults (in scope, no decision).
    """
    eligible = [claim for claim in claims if _eligible(claim, mapping)]
    grouped: dict[int, list[Any]] = {}
    rejected: list[dict[str, Any]] = []
    # The aggregate-vs-row guard runs before grouping: an aggregate seats claim
    # is refused for what it *is* (an institution/document-level total), not
    # because of what the institution happens to name.
    for claim in sorted(
        (c for c in eligible if _get(c, "predicate") in mapping.aggregate_seats_predicates),
        key=lambda c: int(_get(c, "id", 0) or 0),
    ):
        rejected.append(
            {
                "claim_id": _get(claim, "id"),
                "institution_id": _get(claim, "entity_id"),
                "value": _get(claim, "value"),
                "reason": AGGREGATE_SEATS_REFUSED,
            }
        )
    for claim in eligible:
        entity_id = _get(claim, "entity_id")
        if entity_id is None:
            rejected.append({"claim_id": _get(claim, "id"), "reason": "no_entity"})
            continue
        if resolve_institution is not None and resolve_institution(int(entity_id)) is None:
            rejected.append({"claim_id": _get(claim, "id"), "reason": "entity_unresolvable"})
            continue
        grouped.setdefault(int(entity_id), []).append(claim)

    drafts: list[ProgrammeDraft] = []
    for entity_id in sorted(grouped):
        entity_claims = grouped[entity_id]
        by_key: dict[str, Any] = {}
        title_refused = 0
        for name_claim in sorted(
            (
                claim
                for claim in entity_claims
                if _get(claim, "predicate") in mapping.name_predicates
                and _clean(_get(claim, "value"))
            ),
            key=_sort_key,
        ):
            raw_name = _clean(_get(name_claim, "value"))
            assert raw_name is not None
            heading = document_title_token(raw_name)
            if heading is not None:
                # A document heading is the container the claim was read from,
                # not a programme. Refuse it with its reason; never create a row.
                title_refused += 1
                rejected.append(
                    {
                        "claim_id": _get(name_claim, "id"),
                        "institution_id": entity_id,
                        "value": raw_name,
                        "reason": DOCUMENT_TITLE_REFUSED,
                        "document_title_token": heading,
                    }
                )
                continue
            match = normalise_programme_name(raw_name, mapping)
            by_key[match.key] = name_claim
        if not by_key:
            if title_refused:
                # The only names were document headings; each is already
                # reported with its specific reason above.
                continue
            reason = (
                "no_programme_name_claim"
                if not any(_get(c, "predicate") in mapping.name_predicates for c in entity_claims)
                else "blank_programme_name"
            )
            rejected.append({"entity_id": entity_id, "reason": reason})
            continue
        # Split once per institution: a claim qualified to a programme may only
        # prove that programme; an entity-level claim (no qualifier) is the
        # institution's evidence, resolved per field below.
        qualified: dict[str, list[Any]] = {}
        entity_level: list[Any] = []
        for claim in entity_claims:
            qualifier_key = _qualifier_programme_key(claim, mapping)
            if qualifier_key is None:
                entity_level.append(claim)
            else:
                qualified.setdefault(qualifier_key, []).append(claim)
        for key, name_claim in sorted(by_key.items()):
            drafts.append(
                _draft_for_name(
                    entity_id,
                    key,
                    name_claim,
                    qualified.get(key, ()),
                    entity_level,
                    mapping,
                )
            )

    drafts, adjudications = _adjudicate_synonyms(drafts, mapping)
    rejected.extend(adjudications)
    if scoper is not None:
        drafts = _apply_scoping(drafts, grouped, resolve_institution, scoper)
    return drafts, rejected


def _qualifier_programme_key(claim: Any, mapping: ProgrammeMapping) -> str | None:
    qualifier = _get(claim, "qualifier", None)
    if not isinstance(qualifier, Mapping):
        return None
    name = _clean(qualifier.get("programme_name") or qualifier.get("programme"))
    if not name:
        return None
    return normalise_programme_name(name, mapping).key


def _best_claim(
    qualified: Sequence[Any], entity_level: Sequence[Any], predicates: Iterable[str]
) -> Any | None:
    """The best claim for one attribute of one programme.

    A claim qualified with this programme's name is the only claim allowed to
    prove the attribute; when there is none, the best entity-level claim (no
    programme qualifier) is used. Claims qualified to a *different* programme
    are never consulted. ``field_sources`` records the chosen claim id, so a
    shared entity-level value stays traceable to its one claim.
    """
    chosen = _latest(qualified, predicates)
    return chosen if chosen is not None else _latest(entity_level, predicates)


def _draft_for_name(
    entity_id: int,
    key: str,
    name_claim: Any,
    qualified_claims: Sequence[Any],
    entity_level_claims: Sequence[Any],
    mapping: ProgrammeMapping,
) -> ProgrammeDraft:
    raw_name = _clean(_get(name_claim, "value")) or ""
    match = normalise_programme_name(raw_name, mapping)
    sources: dict[str, str] = {str(_get(name_claim, "predicate")): str(_get(name_claim, "id"))}
    reasons: list[str] = []

    if credential_was_defaulted(raw_name, mapping):
        reasons.append("credential_level_defaulted")
    credential = credential_level_for(raw_name, mapping)

    def best(predicates: Iterable[str]) -> Any | None:
        return _best_claim(qualified_claims, entity_level_claims, predicates)

    duration = best(mapping.duration_month_predicates)
    duration_months = None
    if duration is not None and _unit(duration) in {"month", "months", ""}:
        duration_months = as_int(_get(duration, "value"))
        if duration_months is not None and duration_months > 0:
            sources[str(_get(duration, "predicate"))] = str(_get(duration, "id"))
    internship = best(mapping.internship_month_predicates)
    internship_months = None
    if internship is not None and _unit(internship) in {"month", "months"}:
        internship_months = as_float(_get(internship, "value"))
        if internship_months is not None and internship_months >= 0:
            sources[str(_get(internship, "predicate"))] = str(_get(internship, "id"))
    seats_claim = best(mapping.seats_predicates)
    seats = None
    if seats_claim is not None and _unit(seats_claim) in {"count", "seats", ""}:
        seats = as_int(_get(seats_claim, "value"))
        if seats is not None:
            sources[str(_get(seats_claim, "predicate"))] = str(_get(seats_claim, "id"))
    medium_claim = best(mapping.medium_predicates)
    medium = _clean(_get(medium_claim, "value")) if medium_claim is not None else None
    if medium:
        sources[str(_get(medium_claim, "predicate"))] = str(_get(medium_claim, "id"))
    affiliation_claim = best(mapping.affiliated_university_predicates)
    affiliation = (
        _clean(_get(affiliation_claim, "value")) if affiliation_claim is not None else None
    )
    if affiliation:
        sources[str(_get(affiliation_claim, "predicate"))] = str(_get(affiliation_claim, "id"))
    # Programme-scoped recognition is the most specific evidence. Institution
    # recognition is institution-wide, so it is read from the entity-level
    # claims (an institution fact carries no programme qualifier) and
    # inherited by every programme. Pools are walked in that order and an
    # unreadable pool never ends the walk; a grade never outranks a status.
    recognition_claim, unreadable_recognition = _best_recognition_claim(
        (
            (qualified_claims, mapping.recognition_predicates),
            (entity_level_claims, mapping.recognition_predicates),
            (entity_level_claims, mapping.institution_recognition_predicates),
        ),
        mapping,
    )
    # Nothing readable in any pool: keep the fallback claim so UNKNOWN is
    # recorded with its reason and the claim id behind it.
    if recognition_claim is None:
        recognition_claim = unreadable_recognition
    recognition = "unknown"
    if recognition_claim is not None:
        recognition = _normalise_recognition(recognition_claim, mapping)
        if recognition == "unknown":
            reasons.append("recognition_value_ambiguous")
        else:
            # A grade stored in a recognition slot is recorded as the grade
            # predicate it is, never as a recognition status.
            sources[
                recognition_predicate(
                    str(_get(recognition_claim, "predicate", "")),
                    _get(recognition_claim, "value"),
                )
            ] = str(_get(recognition_claim, "id"))

    return ProgrammeDraft(
        institution_id=entity_id,
        name=match.label,
        normalised_name=match.key,
        credential_level=credential,
        source_family=str(_get(name_claim, "predicate", "")).split(".", 1)[0],
        raw_name=raw_name,
        duration_months=duration_months,
        internship_months=internship_months,
        seats=seats,
        medium=medium,
        affiliated_university_name=affiliation,
        recognition_status=recognition,
        field_sources={source_key: value for source_key, value in sources.items() if value},
        review_reasons=tuple(dict.fromkeys(reasons)),
        needs_review=bool(reasons),
    )


#: Reason recorded when one institution's registry-declared synonym names are
#: folded into one programme. The folded name is not lost: the audit entry
#: carries it into the run summary and the claim stays in ``claims``.
DUPLICATE_PROGRAMME_MERGED = "duplicate_programme_name_merged"


def _name_claim_id(draft: ProgrammeDraft, mapping: ProgrammeMapping) -> int:
    """The claim id that proved this draft's name (0 when unknown)."""
    for predicate in mapping.name_predicates:
        value = draft.field_sources.get(predicate)
        if value:
            try:
                return int(value)
            except ValueError:
                continue
    return 0


def _draft_rank(draft: ProgrammeDraft, mapping: ProgrammeMapping) -> tuple[int, int, int]:
    """Order one adjudicated group: a known credential first, then most backed
    fields, then earliest claim.

    A known credential outranks an UNKNOWN one because the survivor's
    ``credential_level`` is authoritative after the fold: merging a master's
    into an unclassified name would throw the only credential evidence away.
    """
    known = int(
        credential_level_for(draft.raw_name or draft.name, mapping) != mapping.credential_default
    )
    return (known, len(draft.field_sources), -_name_claim_id(draft, mapping))


#: Materialisation attribute -> its ``field_sources`` field name. The
#: affiliation's source field is named after the column family, not the draft
#: attribute.
_FOLDABLE: tuple[tuple[str, str], ...] = (
    ("duration_months", "duration_months"),
    ("internship_months", "internship_months"),
    ("seats", "seats"),
    ("medium", "medium"),
    ("affiliated_university_name", "affiliated_university"),
)


def _fold_synonym(
    canonical: ProgrammeDraft, members: Sequence[ProgrammeDraft], mapping: ProgrammeMapping
) -> ProgrammeDraft:
    """Fill a survivor's gaps from its folded members; never overwrite.

    They are the same programme by registry declaration, so a member's value
    for an attribute the survivor lacks is the survivor's value too - with the
    member's claim id kept in ``field_sources`` (provenance is never dropped).
    A recognition status resolved from a member also clears the
    ``recognition_value_ambiguous`` reason that the survivor no longer has.
    """
    bridge = field_for_predicate_map(mapping)
    sources = dict(canonical.field_sources)
    updates: dict[str, Any] = {}
    for attribute, source_field in _FOLDABLE:
        if getattr(canonical, attribute) is not None:
            continue
        for member in members:
            value = getattr(member, attribute)
            if value is None:
                continue
            updates[attribute] = value
            for predicate, claim_id in member.field_sources.items():
                if bridge.get(predicate) == source_field:
                    sources[predicate] = claim_id
                    break
            break
    if canonical.recognition_status == "unknown":
        for member in members:
            if member.recognition_status == "unknown":
                continue
            updates["recognition_status"] = member.recognition_status
            for predicate, claim_id in member.field_sources.items():
                if bridge.get(predicate) == "recognition_status":
                    sources[predicate] = claim_id
            break
    reasons = list(canonical.review_reasons)
    if updates.get("recognition_status", canonical.recognition_status) != "unknown":
        reasons = [reason for reason in reasons if reason != "recognition_value_ambiguous"]
    return replace(
        canonical,
        field_sources=sources,
        review_reasons=tuple(reasons),
        needs_review=bool(reasons),
        **updates,
    )


#: Reason recorded when an adjudicated similar-name pair is decided to be two
#: different programmes: both drafts stay and the heuristic duplicate flag is
#: cleared (never accumulated) with the decision audited.
DISTINCT_PROGRAMME_NAME_KEPT = "distinct_programme_name_kept"

#: Tokens that carry no programme identity in a printed title: connectives,
#: document furniture and part/year words. Credential words are removed
#: separately from the registry's ``credential_rules``; "medical" is generic
#: (almost every name has it) and says nothing about which programme this is.
_IDENTITY_NOISE = frozenset(
    {
        "and",
        "course",
        "degree",
        "for",
        "hons",
        "honours",
        "in",
        "medical",
        "of",
        "part",
        "program",
        "programme",
        "semester",
        "the",
        "year",
        "i",
        "ii",
        "iii",
        "iv",
        "v",
    }
)

#: Generic spellings of the field itself, collapsed to one identity token:
#: "Medical Laboratory Technology", "MLT", "Laboratory Science" and "Medical
#: Technology" are the same field (the synonym group already declares MLT and
#: MLS one programme). A subject qualifier ("Microbiology", "Biochemistry")
#: stays a separate token and keeps two real programmes apart.
_FIELD_IDENTITY_TOKENS = frozenset(
    {"lab", "laboratories", "laboratory", "mls", "mlt", "science", "technology"}
)
_FIELD_IDENTITY = "mltfield"


def _identity_signature(name: str, mapping: ProgrammeMapping) -> str:
    """The subject identity of one printed name, credential spelling removed.

    The same programme prints its credential as an acronym, an expanded phrase,
    a parenthetical abbreviation or not at all ("B.Sc" / "Bachelor of Science"
    / "(B.Sc)"), so credential words are removed here and the credential
    *level* is compared separately. Years and document furniture name the page,
    not the programme. Field spellings collapse to one token (MLT == Medical
    Laboratory Technology), and the distinct tokens are plural-folded and
    concatenated in sorted order: token boundaries are a printing artifact
    ("NEUROSCIENCE TECHNOLOGY" vs "NEUROSCIENCETECHNOLOGY"), so the
    concatenation is the identity.
    """
    credentials = _credential_tokens(mapping)
    kept: list[str] = []
    for token in normalise_name(strip_row_numbering(name)).text.split():
        if token in _IDENTITY_NOISE:
            continue
        if token.isdigit() or (len(token) == 4 and token.startswith("20")):
            continue
        token = _fold_plural(token)
        # A field spelling is identity even when it is also a credential
        # acronym ("MLT"): the credential *level* is compared separately.
        if token in _FIELD_IDENTITY_TOKENS:
            kept.append(_FIELD_IDENTITY)
        elif token not in credentials:
            kept.append(token)
    return "".join(sorted(set(kept)))


@dataclass(frozen=True)
class _NameIdentity:
    """What identifies a programme in a printed name (see ``_name_identity``)."""

    credential: str
    subject: str


def _name_identity(name: str, mapping: ProgrammeMapping) -> _NameIdentity:
    """One printed name reduced to credential level + subject identity."""
    return _NameIdentity(
        credential=credential_level_for(name, mapping),
        subject=_identity_signature(name, mapping),
    )


def _same_programme_basis(left: _NameIdentity, right: _NameIdentity, *, unknown: str) -> str | None:
    """Why two names are one programme, or ``None`` when they are distinct.

    A known-credential conflict (a bachelor's against a master's) is never
    merged. Otherwise equal, non-empty subject identity is the same programme:
    an UNKNOWN credential never vetoes, and callers check compatibility against
    every member of a cluster so UNKNOWN can never bridge two known levels.
    """
    if (
        left.credential != unknown
        and right.credential != unknown
        and left.credential != right.credential
    ):
        return None
    if left.subject and left.subject == right.subject:
        return "same_subject_identity"
    return None


def _adjudicate_synonyms(
    drafts: list[ProgrammeDraft], mapping: ProgrammeMapping
) -> tuple[list[ProgrammeDraft], list[dict[str, Any]]]:
    """Decide every same-institution name pair the heuristic would flag.

    Two declared synonym-group members are the same programme and merge (the
    registry declaration is the authority). Every other similar pair is
    adjudicated by :func:`_same_programme_basis`: the same
    credential-compatible subject identity merges it, anything else keeps both
    drafts. Every outcome is an audit entry (merge: one per folded draft;
    distinct: one per pair), so ``possible_duplicate_programme_name`` can never
    accumulate - it is a question this function answers, not a permanent
    review reason.
    """
    folded: dict[tuple[int, str], dict[str, Any]] = {}
    survivors: dict[tuple[int, str], ProgrammeDraft] = {}

    def fold_group(members: list[ProgrammeDraft], *, basis: str, group: str | None = None) -> None:
        canonical = max(members, key=lambda draft: _draft_rank(draft, mapping))
        others = sorted(
            (member for member in members if member is not canonical),
            key=lambda draft: _draft_rank(draft, mapping),
            reverse=True,
        )
        survivors[(canonical.institution_id, canonical.normalised_name)] = _fold_synonym(
            canonical, others, mapping
        )
        for member in others:
            entry: dict[str, Any] = {
                "entity_id": canonical.institution_id,
                "reason": DUPLICATE_PROGRAMME_MERGED,
                "basis": basis,
                "name": member.name,
                "normalised_name": member.normalised_name,
                "claim_id": _name_claim_id(member, mapping),
                "merged_into": canonical.name,
                "merged_into_normalised_name": canonical.normalised_name,
            }
            if group is not None:
                entry["synonym_group"] = group
            folded[(member.institution_id, member.normalised_name)] = entry

    # Step 1: registry-declared synonym groups.
    groups: dict[tuple[int, str], list[ProgrammeDraft]] = {}
    for draft in drafts:
        group = mapping.synonym_group(draft.normalised_name)
        if group is not None:
            groups.setdefault((draft.institution_id, group), []).append(draft)
    for (_institution_id, group), members in sorted(groups.items()):
        if len(members) > 1:
            fold_group(members, basis="declared_synonym_group", group=group)
    kept = [
        survivors.get((draft.institution_id, draft.normalised_name), draft)
        for draft in drafts
        if (draft.institution_id, draft.normalised_name) not in folded
    ]

    # Step 2: decide every pair. Identity decides same-vs-different for all
    # pairs (an acronym spelling is the same programme even when the heuristic
    # would not flag it); a pair the heuristic *would* flag but identity keeps
    # apart is recorded as distinct, so the flag never comes back.
    identities = [_name_identity(draft.raw_name or draft.name, mapping) for draft in kept]
    unknown = mapping.credential_default
    by_identity: dict[tuple[int, str], list[int]] = {}
    for index, draft in enumerate(kept):
        subject = identities[index].subject
        if subject:
            by_identity.setdefault((draft.institution_id, subject), []).append(index)
    cluster_of: dict[int, int] = {}
    next_cluster = 0
    for members in sorted(by_identity.values()):
        # Seed clusters strongest-first (known credential, most backed) and let a
        # UNKNOWN name join the first cluster it is pairwise compatible with.
        # Compatibility is checked against every member, so UNKNOWN can never
        # bridge a bachelor's and a master's into one programme.
        clusters: list[list[int]] = []
        ordered = sorted(members, key=lambda index: _draft_rank(kept[index], mapping), reverse=True)
        for index in ordered:
            for cluster in clusters:
                if all(
                    _same_programme_basis(identities[index], identities[other], unknown=unknown)
                    is not None
                    for other in cluster
                ):
                    cluster.append(index)
                    break
            else:
                clusters.append([index])
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            fold_group([kept[index] for index in cluster], basis="same_subject_identity")
            for index in cluster:
                cluster_of[index] = next_cluster
            next_cluster += 1

    distinct_pairs: list[tuple[int, int]] = []
    by_institution: dict[int, list[int]] = {}
    for index, draft in enumerate(kept):
        by_institution.setdefault(draft.institution_id, []).append(index)
    for members in by_institution.values():
        for position, left_index in enumerate(members):
            for right_index in members[position + 1 :]:
                left, right = kept[left_index], kept[right_index]
                if not names_are_similar(left.normalised_name, right.normalised_name, mapping):
                    continue
                left_cluster = cluster_of.get(left_index)
                if left_cluster is not None and left_cluster == cluster_of.get(right_index):
                    # Merged through another pair: a "distinct" row would
                    # contradict the merge.
                    continue
                distinct_pairs.append((left_index, right_index))

    audit = list(folded.values())
    for left_index, right_index in distinct_pairs:
        left, right = kept[left_index], kept[right_index]
        audit.append(
            {
                "entity_id": left.institution_id,
                "reason": DISTINCT_PROGRAMME_NAME_KEPT,
                "name": left.name,
                "normalised_name": left.normalised_name,
                "claim_id": _name_claim_id(left, mapping),
                "other_name": right.name,
                "other_normalised_name": right.normalised_name,
                "other_claim_id": _name_claim_id(right, mapping),
            }
        )
    kept = [
        survivors.get((draft.institution_id, draft.normalised_name), draft)
        for draft in kept
        if (draft.institution_id, draft.normalised_name) not in folded
    ]
    audit.sort(key=lambda entry: (entry["entity_id"], entry["normalised_name"], entry["reason"]))
    return kept, audit


def _apply_scoping(
    drafts: list[ProgrammeDraft],
    grouped: Mapping[int, Sequence[Any]],
    resolve_institution: Any | None,
    scoper: Any,
) -> list[ProgrammeDraft]:
    """Run the three-tier scoper over the drafts and apply its decisions.

    The scoper receives the raw claim name (so it can strip row numbering with
    the same rule the grouping used), the institution's country/kind/name and
    the curriculum/regulator claims that back the classifier's evidence.
    """
    from fmd.programmes.service import ScopeInput, evidence_from_claims

    pairs: list[tuple[ProgrammeDraft, ScopeInput]] = []
    for draft in drafts:
        institution_name = None
        country = None
        kind = None
        if resolve_institution is not None:
            entity = resolve_institution(draft.institution_id)
            if entity is not None:
                institution_name = getattr(entity, "canonical_name", None)
                country = getattr(entity, "country", None)
                kind = getattr(entity, "kind", None)
        raw_name = _raw_claim_name(draft)
        inp = ScopeInput(
            institution_id=draft.institution_id,
            raw_name=raw_name,
            normalised_name=draft.normalised_name,
            institution_name=institution_name,
            institution_kind=kind,
            country=country,
            department=draft.affiliated_university_name,
            claims=evidence_from_claims(grouped.get(draft.institution_id, ())),
        )
        pairs.append((draft, inp))
    # scope_all returns one (input, decision) pair per input, in order.
    decisions = dict(scoper.scope_all([inp for _draft, inp in pairs]))
    return [
        draft if decisions.get(inp) is None else draft.with_scope(decisions[inp])
        for draft, inp in pairs
    ]


def _raw_claim_name(draft: ProgrammeDraft) -> str:
    """The claim's verbatim name value for one draft (numbering included).

    The draft's ``name`` is the alias-resolved label; the classifier should
    see what the document actually printed, because a one-off name may be
    numbered or decorated and the verbatim form is what evidence cites.
    """
    return draft.raw_name or draft.name


__all__ = [
    "AGGREGATE_SEATS_REFUSED",
    "ATTRIBUTE_FIELDS",
    "DEFAULT_PROGRAMME_MAPPING",
    "DISTINCT_PROGRAMME_NAME_KEPT",
    "DOCUMENT_TITLE_REFUSED",
    "DUPLICATE_PROGRAMME_MERGED",
    "NameMatch",
    "ProgrammeDraft",
    "ProgrammeMapping",
    "as_float",
    "as_int",
    "credential_level_for",
    "credential_was_defaulted",
    "field_for_predicate_map",
    "names_are_similar",
    "normalise_programme_name",
    "programme_drafts",
]
