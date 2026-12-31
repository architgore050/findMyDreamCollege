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
  folded into the best-backed draft (audited, never silently dropped). Two
  names that are merely *similar* stay separate and are flagged
  ``needs_review`` — collapsing them would merge two real programmes.

Nothing here reads the network, the database or a clock. The orchestration
stage in :mod:`fmd.orchestrate.ingest` owns persistence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from fmd.er.normalise import normalise_name
from fmd.programmes.normalise import document_title_token, strip_row_numbering
from fmd.programmes.taxonomy import SCOPE_UNCERTAIN_REASON, ScopeDecision
from fmd.recognition import (
    choose_recognition_claim,
    parse_recognition_value,
    recognition_grade,
    recognition_predicate,
    recognition_rank,
)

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
    # ``programme.medium`` never had a schema, predicate or registry row: the
    # one medium vocabulary is the curriculum family's ``curriculum.medium``.
    "medium_predicates": ["curriculum.medium"],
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
    # similar-but-undeclared names stay in review. The variant keys beyond
    # bsc mlt/bsc mls are the bare and lab-abbreviated spellings the corpus
    # prints for the same credential (KUHS-style listings: "Medical
    # Laboratory Technology", "B.Sc. Medical Lab Technology"); the second
    # group is the singular/plural bachelor's laboratory-science pair.
    "synonym_groups": [
        {
            "key": "bachelor_medical_laboratory",
            "members": [
                "bsc mlt",
                "bsc mls",
                "medical laboratory technology",
                "medical laboratory science",
                "clinical laboratory science",
                "b sc medical lab technology",
                "medical lab technology",
                "bachelor medical lab technology",
                # "B.Sc MLT course" — the trailing page-furniture word the
                # corpus prints after the same credential.
                "b sc mlt course",
            ],
        },
        {
            "key": "bachelor_laboratory_science",
            "members": [
                "bachelor laboratory science",
                "bachelor laboratory sciences",
            ],
        },
        # Genuine variant spellings of one programme at one institution,
        # enumerated from the drained13 duplicate flags (phase-2 analysis):
        # tokenisation twins (``b sc``/``bsc``) and long/short prints of the
        # same credential. Distinct subjects (KUHS siblings, MSc
        # specialisations) deliberately get NO group — the distinctive-
        # subject threshold below adjudicates those as distinct.
        {
            "key": "bachelor_medical_biochemistry",
            "members": [
                "bachelor science medical biochemistry",
                "b sc medical biochemistry",
                "bsc medical biochemistry",
                "bachelor science medical biochemistry b sc medical biochemistry",
            ],
        },
        {
            "key": "bachelor_medical_microbiology",
            "members": [
                "b sc medical microbiology",
                "bachelor science medical microbiology",
            ],
        },
        {
            "key": "bachelor_optometry",
            "members": [
                "b sc optometry degree course",
                "bsc optometry degree course",
                "bachelor science optometry",
                "bsc optometry",
            ],
        },
        {
            "key": "bachelor_emergency_medical_technology",
            "members": [
                "bachelor science emergency medical technology b sc emt",
                "bsc emergency medical technology",
            ],
        },
        {
            "key": "bachelor_neuroscience_technology",
            "members": [
                "second year b sc neuroscience technology",
                "b sc neuroscience technology",
            ],
        },
        {
            "key": "m_phil_psychiatric_social_work",
            "members": [
                "m phil psychiatric social work",
                "m phil psychiatric social work part ii",
            ],
        },
        {
            "key": "master_medical_laboratory_technology_vocational",
            "members": [
                "m voc medical laboratory technology",
                "master medical laboratory technology m voc mlt",
            ],
        },
    ],
    # Field words shared by every sibling programme of an institution: they
    # say which *family* a name belongs to, never which programme it is, so
    # similarity is judged on the remaining distinctive subject tokens.
    # ``lab`` is the corpus's printed abbreviation of ``laboratory``.
    "generic_subject_tokens": ["medical", "laboratory", "lab", "science", "technology"],
    # Subject-token Jaccard floor for ``names_are_similar`` (see its
    # docstring for the derived values): genuine spelling variants score
    # 0.5-1.0, distinct sibling programmes at one institution score <= 0.33.
    "similar_name_subject_threshold": 0.5,
    # SequenceMatcher ratio floor for folding a stale stored row into its
    # most similar current row (materialise.py). Derived from the measured
    # pairs: genuine stale folds score >= 0.824 ("3 b sc mlt" -> "bsc mlt"
    # 0.824, "bsc mlt" -> "bsc mls" 0.857, long technology/sciences forms
    # 0.825) while the observed wrong folds score <= 0.727 (PGD Analytical
    # Chemistry -> PGD Geriatric Medicine long forms 0.727; B.Sc. Fabric &
    # Apparel -> MSc Food Safety 0.4-0.51). 0.75 sits in the measured gap.
    "stale_fold_min_ratio": 0.75,
}


#: Reason recorded for every aggregate ``seats.total`` claim: the value was
#: read and deliberately discarded, never written into a per-programme row.
#: The claim itself stays in ``claims`` (append-only evidence is never lost);
#: this entry makes the discard auditable.
AGGREGATE_SEATS_REFUSED = "seats_total_aggregate_not_programme_intake"

#: Reason recorded when a ``*.programme_name`` claim is a document heading
#: (syllabus/curriculum/regulations/prospectus) rather than a programme. The
#: claim is refused before grouping, so the booklet never becomes a programme
#: row; the claim itself stays in ``claims``. The same reason is stored on a
#: row the materialisation reconciliation retires.
DOCUMENT_TITLE_REFUSED = "document_title_not_programme_name"

#: Reason recorded on a draft when an unqualified (entity-level) attribute
#: claim was skipped for it because the claim's own extraction names a
#: different programme. The claim still proves the programme its extraction
#: names; it must not bleed onto a sibling programme of the same institution
#: merely because it carries no programme qualifier.
ATTRIBUTE_PROGRAMME_MISMATCH = "attribute_programme_mismatch"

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
    #: Field words shared by every sibling programme (registry data): stripped
    #: (with credential tokens) before subject similarity is judged.
    generic_subject_tokens: tuple[str, ...] = ()
    #: Distinctive-subject Jaccard floor for ``names_are_similar`` (registry data).
    similar_name_subject_threshold: float = 0.5
    #: SequenceMatcher ratio floor for stale-row folding (registry data).
    stale_fold_min_ratio: float = 0.75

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
        generic_tokens = tuple(
            dict.fromkeys(
                _text(token).casefold()
                for token in (raw.get("generic_subject_tokens") or ())
                if _text(token)
            )
        )
        threshold_raw = raw.get("similar_name_subject_threshold", 0.5)
        threshold = float(threshold_raw)  # a non-numeric registry value fails fast
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"programme_mapping.similar_name_subject_threshold: {threshold} outside [0, 1]"
            )
        fold_raw = raw.get("stale_fold_min_ratio", 0.75)
        fold_ratio = float(fold_raw)  # a non-numeric registry value fails fast
        if not 0.0 <= fold_ratio <= 1.0:
            raise ValueError(f"programme_mapping.stale_fold_min_ratio: {fold_ratio} outside [0, 1]")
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
            generic_subject_tokens=generic_tokens,
            similar_name_subject_threshold=threshold,
            stale_fold_min_ratio=fold_ratio,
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
    """Tokens that name a credential rather than a subject (registry-derived).

    The MLT/MLS identity abbreviations are subjects, not generic credentials:
    ``bsc mlt`` names its subject in the abbreviation, so removing ``mlt``
    would leave the key subjectless. Generic credential tokens (bachelor, b,
    sc, diploma, master, ...) are removed; identity tokens are kept.
    """
    tokens: set[str] = set()
    for _level, terms in mapping.credential_rules:
        for term in terms:
            tokens.update(normalise_name(term).text.split())
    tokens.difference_update({"mlt", "mls", "bmlt", "bmls", "dmlt"})
    return frozenset(tokens)


def _subject_tokens(key: str, mapping: ProgrammeMapping) -> frozenset[str]:
    """Plural-folded subject tokens of one key (credential tokens removed)."""
    credentials = _credential_tokens(mapping)
    return frozenset(_fold_plural(token) for token in _tokens(key) if token not in credentials)


def _subject_jaccard(a: str, b: str, mapping: ProgrammeMapping) -> float:
    left, right = _subject_tokens(a, mapping), _subject_tokens(b, mapping)
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _generic_subject_tokens(mapping: ProgrammeMapping) -> frozenset[str]:
    """Plural-folded generic field tokens (registry data, never forked)."""
    return frozenset(_fold_plural(token) for token in mapping.generic_subject_tokens)


def _distinctive_subject_tokens(key: str, mapping: ProgrammeMapping) -> frozenset[str]:
    """Subject tokens that can distinguish one programme from its siblings.

    Subject tokens minus the registry's generic field words (``medical``,
    ``laboratory``, ``science``, ``technology`` …): those are shared by every
    sibling at the institution, so counting them manufactures similarity
    between distinct programmes (``medical biochemistry`` vs ``medical
    microbiology`` shared ``medical``/``science`` and scored 0.5). Credential
    tokens are already removed by :func:`_subject_tokens` from the same
    ``credential_rules`` lists — one derivation, no fork. Identity
    abbreviations (``mlt``) survive both strips.
    """
    generic = _generic_subject_tokens(mapping)
    return frozenset(token for token in _subject_tokens(key, mapping) if token not in generic)


def _distinctive_jaccard(a: str, b: str, mapping: ProgrammeMapping) -> float:
    """Jaccard over distinctive subject tokens (see derived values below).

    When both names are distinctive-empty (the generic long forms of the
    same family, e.g. ``medical laboratory technology`` vs ``medical lab
    technology``) there is no distinctive evidence either way, so the full
    subject Jaccard decides. When exactly one side is distinctive-empty the
    pair shares no distinctive subject: 0.0.
    """
    left, right = _distinctive_subject_tokens(a, mapping), _distinctive_subject_tokens(b, mapping)
    if not left and not right:
        return _subject_jaccard(a, b, mapping)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _joined_equal(a: str, b: str) -> bool:
    """Exact equality after joining plural-folded tokens (tokenisation twins).

    ``b sc optometry …`` and ``bsc optometry …`` (and a glued subject token
    against its spaced print) are the same name tokenised differently; the
    joined forms are byte-identical, so the pair is exact-equal, not merely
    similar.
    """
    left = "".join(_fold_plural(token) for token in a.split() if token)
    right = "".join(_fold_plural(token) for token in b.split() if token)
    return bool(left) and left == right


def _credentials_compatible(a: str, b: str, mapping: ProgrammeMapping) -> bool:
    """False only when both credential levels are known and different."""
    level_a = credential_level_for(a, mapping)
    level_b = credential_level_for(b, mapping)
    unknown = mapping.credential_default
    return not (level_a != unknown and level_b != unknown and level_a != level_b)


def names_are_similar(a: str, b: str, mapping: ProgrammeMapping) -> bool:
    """True when two *different* keys might name the same programme.

    Credential level is a first-class gate: a bachelor's and a master's (or a
    B.Sc. and an M.Sc.) are different programmes however many words they
    share. Within compatible credentials, two exact/variant signals decide:

    * joined-token equality — the plural-folded joined forms are identical
      (tokenisation twins: ``b sc optometry degree course`` vs ``bsc
      optometry degree course``, joined Jaccard 1.0 by construction); and
    * distinctive-subject similarity — the Jaccard index of the two names'
      *distinctive* subject tokens (generic field words and credential
      tokens stripped, see :func:`_distinctive_subject_tokens`) must reach
      the registry threshold (``similar_name_subject_threshold``, 0.5).

    The 0.5 floor is derived from the corpus shapes it must separate,
    measured on the drained13 duplicate pairs. Genuine variants score
    0.5–1.0 (``{mlt, course}`` vs ``{mlt}`` = 0.5; twins 1.0; the generic
    long forms fall back to subject Jaccard, lab-abbreviation 2/4 = 0.5).
    Distinct siblings score below: KUHS-style ``medical biochemistry`` vs
    ``medical microbiology`` distinctive ``{biochemistry}`` vs
    ``{microbiology}`` = 0.0 (subject Jaccard was 0.5 — the shared generic
    words manufactured the flag); MSc MLT specialisations ``{mlt,
    biochemistry}`` vs ``{mlt, microbiology}`` = 1/3; MLT vs Emergency
    Medical Technology distinctive-empty vs ``{emergency, emt}`` = 0.0.
    Below the threshold the pair is distinct programmes sharing generic
    words, not a duplicate, and no flag is raised.

    Deliberately conservative: it never merges, it only raises ``needs_review``.
    Equal keys are handled before this is called, and declared synonyms have
    already folded, so ``bsc mlt`` vs ``bsc mls`` (distinctive Jaccard 0) is not
    flagged here — the synonym adjudication handled it.
    """
    if not _tokens(a) or not _tokens(b):
        return False
    if not _credentials_compatible(a, b, mapping):
        return False
    if _joined_equal(a, b):
        return True
    return _distinctive_jaccard(a, b, mapping) >= mapping.similar_name_subject_threshold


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
    pools: Sequence[tuple[Sequence[Any], Iterable[str]]],
) -> tuple[Any | None, Any | None]:
    """(best readable claim, best unreadable claim) across recognition pools.

    ``pools`` are ``(claims, predicates)`` pairs in priority order
    (programme-scoped wording before institution-wide). The walk itself lives in
    :func:`fmd.recognition.choose_recognition_claim`, shared with scoring: an
    unreadable claim never ends the walk and a NAAC grade never outranks a
    recognition status.
    """
    return choose_recognition_claim(
        pools,
        predicate_of=lambda claim: str(_get(claim, "predicate", "")),
        order=_sort_key,
        rank=lambda claim: recognition_rank(_get(claim, "value")),
    )


def merge_inheritable_predicates(mapping: ProgrammeMapping) -> frozenset[str]:
    """Predicates whose ``field_sources`` entry a stored-row fold may inherit.

    Folding a duplicate row into its survivor merges *identity*: the folded
    row's programme-name claims and recognition claims are evidence about the
    same programme/institution, so the survivor keeps them. Attribute sources
    (duration, internship, seats, medium, affiliation, exam) are NEVER
    inherited: the folded row's attribute claim was qualified for the folded
    draft (or bled onto it before qualification existed), and copying its
    pointer onto the survivor would reintroduce exactly the bleed the
    attribute-qualification pass removed — a survivor citing a claim that
    proves a different programme, with its own column still NULL. The
    survivor keeps its own draft-sourced attributes or stays honestly thin.
    Derived from the mapping's predicate lists, so the registry vocabulary
    is the single source of truth.
    """
    return frozenset(
        {
            *mapping.name_predicates,
            *mapping.recognition_predicates,
            *mapping.institution_recognition_predicates,
        }
    )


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
        extraction_names = _extraction_programme_keys(entity_claims, mapping)
        for key, name_claim in sorted(by_key.items()):
            drafts.append(
                _draft_for_name(
                    entity_id,
                    key,
                    name_claim,
                    qualified.get(key, ()),
                    entity_level,
                    mapping,
                    extraction_names=extraction_names,
                )
            )

    drafts, merges = _adjudicate_synonyms(drafts, mapping)
    rejected.extend(merges)
    drafts, distinct = _flag_similar_names(drafts, mapping)
    rejected.extend(distinct)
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


def _conflict_reason(
    chosen: Any | None,
    pool: Sequence[Any],
    *,
    value_of: Any,
) -> str | None:
    """``conflicting_claims:<predicate>:<winner id>:<rival id>`` (ARCH-16/CR-45).

    ``pool`` is the usable claim pool the deterministic pick drew from and
    ``value_of`` extracts the normalised comparable value (``None`` when a
    claim is not usable for this attribute). A rival is any pool claim
    whose value differs from the chosen claim's; the strongest rival by the
    same ``(confidence, id)`` ordering is named. Returns ``None`` when the
    pool agrees.
    """
    if chosen is None:
        return None
    chosen_value = value_of(chosen)
    if chosen_value is None:
        return None
    rivals = [
        claim for claim in pool if (value := value_of(claim)) is not None and value != chosen_value
    ]
    if not rivals:
        return None
    rival = max(rivals, key=_sort_key)
    return (
        f"conflicting_claims:{_get(chosen, 'predicate')}:{_get(chosen, 'id')}:{_get(rival, 'id')}"
    )


def _extraction_programme_keys(
    entity_claims: Sequence[Any], mapping: ProgrammeMapping
) -> dict[Any, set[str]]:
    """Programmes each extraction names, by ``extraction_id``.

    Only claims that carry an extraction id participate: a claim from an
    extraction with no programme-name claim (or no extraction id at all, as in
    offline fixtures) names nothing, so it stays entity-level evidence. A
    document-title heading is not a programme name and names nothing here.
    """
    by_extraction: dict[Any, set[str]] = {}
    for claim in entity_claims:
        if _get(claim, "predicate") not in mapping.name_predicates:
            continue
        extraction_id = _get(claim, "extraction_id", None)
        if extraction_id is None:
            continue
        raw_name = _clean(_get(claim, "value"))
        if not raw_name or document_title_token(raw_name) is not None:
            continue
        by_extraction.setdefault(extraction_id, set()).add(
            normalise_programme_name(raw_name, mapping).key
        )
    return by_extraction


def _extraction_names_target(names: set[str], target_key: str, mapping: ProgrammeMapping) -> bool:
    """Whether an extraction's named programmes include the target programme.

    A declared synonym of the target counts as naming it: the synonym fold
    treats the two keys as one programme, so an attribute from an extraction
    naming the synonym proves the target.
    """
    if target_key in names:
        return True
    group = mapping.synonym_group(target_key)
    return group is not None and any(mapping.synonym_group(name) == group for name in names)


def _draft_for_name(
    entity_id: int,
    key: str,
    name_claim: Any,
    qualified_claims: Sequence[Any],
    entity_level_claims: Sequence[Any],
    mapping: ProgrammeMapping,
    *,
    extraction_names: Mapping[Any, set[str]] | None = None,
) -> ProgrammeDraft:
    raw_name = _clean(_get(name_claim, "value")) or ""
    match = normalise_programme_name(raw_name, mapping)
    sources: dict[str, str] = {str(_get(name_claim, "predicate")): str(_get(name_claim, "id"))}
    reasons: list[str] = []

    if credential_was_defaulted(raw_name, mapping):
        reasons.append("credential_level_defaulted")
    # Attribute-bleed qualification: an unqualified claim applies to this
    # draft only when its own extraction does not name a different programme.
    # Extractions naming this programme (or a declared synonym), and
    # extractions naming no programme at all, keep today's entity-level rule.
    if extraction_names:
        attribute_predicates = {
            *mapping.duration_month_predicates,
            *mapping.internship_month_predicates,
            *mapping.seats_predicates,
            *mapping.medium_predicates,
            *mapping.affiliated_university_predicates,
            *mapping.recognition_predicates,
            *mapping.institution_recognition_predicates,
        }
        usable_entity_level: list[Any] = []
        mismatch = False
        for claim in entity_level_claims:
            extraction_id = _get(claim, "extraction_id", None)
            names = extraction_names.get(extraction_id) if extraction_id is not None else None
            if names and not _extraction_names_target(names, key, mapping):
                if str(_get(claim, "predicate", "") or "") in attribute_predicates:
                    mismatch = True
                continue
            usable_entity_level.append(claim)
        entity_level_claims = usable_entity_level
        if mismatch:
            reasons.append(ATTRIBUTE_PROGRAMME_MISMATCH)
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
        )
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

    # ARCH-16/CR-45: distinct supported values for one attribute are a
    # conflict, never a silent confidence win. The deterministic pick above
    # still decides what displays (and what ``field_sources`` cites), but
    # the draft flags ``needs_review`` with both claim ids so the
    # disagreement reaches a human instead of vanishing into ``max``.
    def _pool(predicates: Iterable[str], value_of: Any) -> list[Any]:
        qualified_usable = [
            claim
            for claim in qualified_claims
            if _get(claim, "predicate") in predicates and value_of(claim) is not None
        ]
        if qualified_usable:
            return qualified_usable
        return [
            claim
            for claim in entity_level_claims
            if _get(claim, "predicate") in predicates and value_of(claim) is not None
        ]

    def _duration_value(claim: Any) -> int | None:
        value = as_int(_get(claim, "value"))
        if value is None or value <= 0 or _unit(claim) not in {"month", "months", ""}:
            return None
        return value

    def _internship_value(claim: Any) -> float | None:
        value = as_float(_get(claim, "value"))
        if value is None or value < 0 or _unit(claim) not in {"month", "months"}:
            return None
        return value

    def _seats_value(claim: Any) -> int | None:
        value = as_int(_get(claim, "value"))
        if value is None or _unit(claim) not in {"count", "seats", ""}:
            return None
        return value

    for chosen_claim, predicates, value_of in (
        (duration, mapping.duration_month_predicates, _duration_value),
        (internship, mapping.internship_month_predicates, _internship_value),
        (seats_claim, mapping.seats_predicates, _seats_value),
    ):
        conflict = _conflict_reason(chosen_claim, _pool(predicates, value_of), value_of=value_of)
        if conflict is not None:
            reasons.append(conflict)

    def _recognition_value(claim: Any) -> str | None:
        status = _normalise_recognition(claim, mapping)
        return status if status != "unknown" else None

    for pool_claims, predicates in (
        (qualified_claims, mapping.recognition_predicates),
        (entity_level_claims, mapping.recognition_predicates),
        (entity_level_claims, mapping.institution_recognition_predicates),
    ):
        readable = [
            claim
            for claim in pool_claims
            if _get(claim, "predicate") in predicates and _recognition_value(claim) is not None
        ]
        if not readable:
            continue
        conflict = _conflict_reason(recognition_claim, readable, value_of=_recognition_value)
        if conflict is not None:
            reasons.append(conflict)
        break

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

#: Audit reason for a same-institution pair adjudicated as DISTINCT
#: programmes: credential-compatible names sharing a subject word but below
#: the similarity threshold. No flag is raised; the audit entry is the
#: recorded outcome that clears the pair from duplicate review.
DISTINCT_PROGRAMME_NAME = "distinct_programme_name"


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


def _draft_rank(draft: ProgrammeDraft, mapping: ProgrammeMapping) -> tuple[int, int]:
    """Order one synonym group: most backed fields first, then earliest claim."""
    return (len(draft.field_sources), -_name_claim_id(draft, mapping))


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


def _adjudicate_synonyms(
    drafts: list[ProgrammeDraft], mapping: ProgrammeMapping
) -> tuple[list[ProgrammeDraft], list[dict[str, Any]]]:
    """Fold registry-declared synonym names of one institution into one draft.

    Only members of a declared ``programme_mapping.synonym_groups`` group merge,
    and only within one institution: the kept draft is the one with the most
    backed attributes (ties: earliest name claim), so the merge never loses
    evidence. The folded draft is reported as an audit entry with its name and
    claim id; similar-but-undeclared names stay separate and keep the
    ``possible_duplicate_programme_name`` review flag.
    """
    groups: dict[tuple[int, str], list[ProgrammeDraft]] = {}
    for draft in drafts:
        group = mapping.synonym_group(draft.normalised_name)
        if group is not None:
            groups.setdefault((draft.institution_id, group), []).append(draft)
    folded: dict[tuple[int, str], dict[str, Any]] = {}
    survivors: dict[tuple[int, str], ProgrammeDraft] = {}
    for (institution_id, group), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        canonical = max(members, key=lambda draft: _draft_rank(draft, mapping))
        others = [member for member in members if member is not canonical]
        survivors[(canonical.institution_id, canonical.normalised_name)] = _fold_synonym(
            canonical, others, mapping
        )
        for member in others:
            folded[(member.institution_id, member.normalised_name)] = {
                "entity_id": institution_id,
                "reason": DUPLICATE_PROGRAMME_MERGED,
                "synonym_group": group,
                "name": member.name,
                "normalised_name": member.normalised_name,
                "claim_id": _name_claim_id(member, mapping),
                "merged_into": canonical.name,
                "merged_into_normalised_name": canonical.normalised_name,
            }
    kept = [
        survivors.get((draft.institution_id, draft.normalised_name), draft)
        for draft in drafts
        if (draft.institution_id, draft.normalised_name) not in folded
    ]
    audit = sorted(
        folded.values(), key=lambda entry: (entry["entity_id"], entry["normalised_name"])
    )
    return kept, audit


def _flag_similar_names(
    drafts: list[ProgrammeDraft], mapping: ProgrammeMapping
) -> tuple[list[ProgrammeDraft], list[dict[str, Any]]]:
    """Mark (never merge) similar names; audit distinct pairs below threshold.

    Pairs at/above the similarity threshold keep the
    ``possible_duplicate_programme_name`` flag (undeclared leftovers for a
    human). Credential-compatible pairs sharing a subject word but below the
    threshold are adjudicated distinct: no flag, and one audit entry per pair
    records the outcome and the measured subject Jaccard.
    """
    by_institution: dict[int, list[ProgrammeDraft]] = {}
    for draft in drafts:
        by_institution.setdefault(draft.institution_id, []).append(draft)
    flagged: list[ProgrammeDraft] = []
    for draft in drafts:
        reason = None
        for other in by_institution.get(draft.institution_id, ()):
            if other is draft or other.normalised_name == draft.normalised_name:
                continue
            if names_are_similar(draft.normalised_name, other.normalised_name, mapping):
                reason = f"possible_duplicate_programme_name:{other.name}"
                break
        if reason is None:
            flagged.append(draft)
            continue
        reasons = tuple(dict.fromkeys([*draft.review_reasons, reason]))
        # dataclasses.replace keeps every other field (including the W9 scope
        # state) exactly as the scoping tiers produced it.
        flagged.append(replace(draft, needs_review=True, review_reasons=reasons))
    distinct: list[dict[str, Any]] = []
    for institution_id in sorted(by_institution):
        members = sorted(by_institution[institution_id], key=lambda draft: draft.normalised_name)
        for index, left in enumerate(members):
            for right in members[index + 1 :]:
                if left.normalised_name == right.normalised_name:
                    continue
                if names_are_similar(left.normalised_name, right.normalised_name, mapping):
                    continue
                if not _credentials_compatible(
                    left.normalised_name, right.normalised_name, mapping
                ):
                    continue
                shared = _subject_tokens(left.normalised_name, mapping) & _subject_tokens(
                    right.normalised_name, mapping
                )
                if not shared:
                    continue
                distinct.append(
                    {
                        "entity_id": institution_id,
                        "reason": DISTINCT_PROGRAMME_NAME,
                        "name": left.name,
                        "normalised_name": left.normalised_name,
                        "other_name": right.name,
                        "other_normalised_name": right.normalised_name,
                        # The Jaccard that decided: distinctive-subject, after
                        # generic/credential stripping (the old subject Jaccard
                        # counted shared generic words and manufactured flags).
                        "distinctive_subject_jaccard": round(
                            _distinctive_jaccard(
                                left.normalised_name, right.normalised_name, mapping
                            ),
                            4,
                        ),
                        "similar_name_subject_threshold": (mapping.similar_name_subject_threshold),
                    }
                )
    return flagged, distinct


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
    "ATTRIBUTE_PROGRAMME_MISMATCH",
    "ATTRIBUTE_FIELDS",
    "DEFAULT_PROGRAMME_MAPPING",
    "DISTINCT_PROGRAMME_NAME",
    "DUPLICATE_PROGRAMME_MERGED",
    "NameMatch",
    "ProgrammeDraft",
    "ProgrammeMapping",
    "as_float",
    "as_int",
    "credential_level_for",
    "credential_was_defaulted",
    "field_for_predicate_map",
    "merge_inheritable_predicates",
    "names_are_similar",
    "normalise_programme_name",
    "programme_drafts",
]
