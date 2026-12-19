"""Parse the recognition wording Indian regulators print into one vocabulary.

A recognition claim keeps the document's wording as its value: the UGC prints
``2(f)``, ``2(f) & 12B`` or ``Section-III``; accreditation pages print
``NAAC A+ Grade``, ``Accredited by NAAC as grade 'B+'`` or a Hindi sentence.
``config/weights.yaml`` can only map a small vocabulary (``recognised /
conditional / unrecognised / unknown`` for ``recognition_status`` and
``A++ .. D`` for ``naac_grade``), so the wording is parsed here first and the
raw string stays on the claim (``qualifier_json.raw_value``) for provenance
(invariant 3: the quote always resolves; the value is a readable form of it).

Why every UGC recognition component reads as ``recognised``
------------------------------------------------------------
``status`` is a small vocabulary of recognition components:

* ``2(f)`` - the institution is recognised by the UGC and eligible for grants.
* ``12B`` - the institution is eligible for central assistance. The UGC grants
  12(B) only to institutions already covered by 2(f), so 12(B) implies 2(f);
  a combination adds no component the single word does not already carry.
* ``Section-III`` - the institution is a deemed university under s.3 of the
  UGC Act, a separate institution-level recognition.

All of them are positive institution-level recognitions, so all of them parse
to ``recognised``; the component set is kept to rank them later
(:func:`fmd.ingest.recognition.decide_recognition`). None of them is a
*programme* approval, so the programme-level predicate keeps its registry
reject patterns.

A NAAC grade is not a recognition status
----------------------------------------
A NAAC grade measures academic quality, not recognition, so grade wording
routes to the ``naac_grade`` transform (``ParsedRecognition.transform``).
Wording carrying both a UGC status and a NAAC grade is read as the UGC status:
that is this predicate's declared meaning, and the grade has its own
predicate (``accreditation.naac_grade``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

#: The predicates that carry regulator recognition wording. Only the
#: institution-level one is deduplicated by value: a programme-level claim is
#: per programme and two programmes may print the same status.
RECOGNITION_PREDICATES = frozenset(
    {
        "accreditation.recognition_status",
        "accreditation.institution_recognition_status",
    }
)

RecognitionKind = Literal["recognised", "conditional", "unrecognised", "naac_grade", "unknown"]

#: Component patterns tolerate the spellings the UGC payload and the
#: accreditation documents actually print: ``2(f)``/``2f``,
#: ``12B``/``12 (B)``/``12 B``, ``Section-III``/``Section III`` and the
#: statutory name of the s.3 status, ``deemed to be university``.
_COMPONENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "2f": re.compile(r"(?:(?<![\w.])2\s*\(\s*f\s*\)|(?<![\w.])2f(?![\w]))", re.IGNORECASE),
    "12b": re.compile(r"(?:(?<![\w.])12\s*(?:\(\s*b\s*\)|b)(?![\w]))", re.IGNORECASE),
    "section3": re.compile(
        r"section\s*[-\u2013]?\s*(?:iii|3)\b"
        r"|deemed[\s-]+(?:to[\s-]+be[\s-]+)?universit(?:y|ies)",
        re.IGNORECASE,
    ),
}

#: One grade token: a quality letter plus up to two ``+`` marks. The token is
#: matched whole -- a bare ``A`` alternative before ``A+`` (or a trailing
#: ``\b`` after ``+``, which is not a word boundary) truncates ``A+``/``A++``
#: to ``A`` and scores the wrong band. The lookarounds reject a partial token
#: (``A`` inside ``A++`` or ``AA``) and a dotted abbreviation (``B.Pharm``).
#: Lowercase is accepted only when a ``+`` follows: a bare lowercase ``a`` is
#: the English article, not a grade. Only case and whitespace are normalised.
GRADE_TOKEN = re.compile(
    r"(?<![\w+])(?P<grade>(?:[OABCD]|[oabcd](?=[ \t]*\+))(?:[ \t]*\+){0,2})(?![\w+])(?!\.\w)"
)

#: Words that make a nearby grade token a real grade rather than a stray
#: letter: ``A Grade``, ``NAAC A+``, ``accredited with B+``.
_GRADE_CONTEXT = re.compile(r"(?i)\b(?:naac|grade[sd]?|accredit(?:ed|ation)?)\b")

#: The predicate that owns a NAAC grade fact. A grade printed in a recognition
#: slot is this fact, never a recognition status.
NAAC_GRADE_PREDICATE = "accreditation.naac_grade"

#: A printed negative recognition is a value, not a missing one. Only the
#: explicit "not recognised/approved" wording is read; a bare "NO" answer stays
#: UNKNOWN (its polarity is recorded separately by the extractor).
_NOT_RECOGNISED = re.compile(r"(?i)\b(?:not|no longer)\s+(?:recognised|recognized|approved)\b")

#: Already-canonical tokens pass through so re-parsing a normalised claim is a
#: fixed point (idempotence: parse(parse(x).value).value == parse(x).value).
_STATUS_TOKENS: dict[str, RecognitionKind] = {
    "recognised": "recognised",
    "recognized": "recognised",
    "conditional": "conditional",
    "provisional": "conditional",
    "unrecognised": "unrecognised",
    "unrecognized": "unrecognised",
    "unknown": "unknown",
}


def recognition_components(status: object) -> frozenset[str]:
    """Recognition components printed by ``status`` (12(B) implies 2(f))."""
    text = " ".join(str(status or "").split())
    parts = {name for name, pattern in _COMPONENT_PATTERNS.items() if pattern.search(text)}
    if "12b" in parts:
        parts.add("2f")
    return frozenset(parts)


@dataclass(frozen=True)
class ParsedRecognition:
    """One recognition wording read into the configured vocabulary.

    ``raw`` is always the untouched printed string; ``value`` is what the
    scoring transform consumes; ``transform`` names the transform that can
    score it (``None`` when nothing can). ``components`` is the UGC component
    set, kept so the reconciler can rank rows without re-parsing.
    """

    raw: str
    kind: RecognitionKind
    value: str
    transform: Literal["recognition_status", "naac_grade"] | None = None
    components: frozenset[str] = frozenset()

    def as_qualifier(self) -> dict[str, Any]:
        """The provenance keys recorded beside the normalised claim value."""
        payload: dict[str, Any] = {"raw_value": self.raw, "recognition_kind": self.kind}
        if self.components:
            payload["recognition_components"] = sorted(self.components)
        return payload

    def identity(self) -> tuple[str, str]:
        """Dedupe identity: the same printed fact, not merely the same words.

        ``12B`` and ``2(f) & 12B`` carry the same component set after the
        12(B) => 2(f) implication, so they are one fact; ``2(f)`` alone is a
        different (weaker) one. Grades compare by the full token.
        """
        if self.kind == "naac_grade":
            return ("grade", self.value)
        grade = grade_token(self.raw)
        if grade is not None:
            # A bare token under a grade field is the grade fact even though the
            # parser has no context word to call it one.
            return ("grade", grade)
        if self.components:
            return ("status", "+".join(sorted(self.components)))
        if self.kind in {"recognised", "conditional", "unrecognised"}:
            # A bare canonical token (legacy or already-normalised row) is the
            # same fact as another copy of it.
            return ("status", self.kind)
        return ("unknown", " ".join(self.raw.casefold().split()))


def _grade_in_context(text: str) -> str | None:
    """The first grade token that sits in grade wording, whole and normalised."""
    matches = list(GRADE_TOKEN.finditer(text))
    if not matches:
        return None
    # A plus-bearing token is never the article "a": prefer it over a bare
    # letter when the quote contains both ("a grade of A+").
    ordered = sorted(matches, key=lambda match: ("+" not in match.group("grade"), match.start()))
    for match in ordered:
        before = text[max(0, match.start() - 120) : match.start()]
        after = text[match.end() : match.end() + 40]
        if _GRADE_CONTEXT.search(before) or _GRADE_CONTEXT.search(after):
            return re.sub(r"\s+", "", match.group("grade")).upper()
    return None


def parse_recognition_value(value: object) -> ParsedRecognition:
    """Read one printed recognition wording into the configured vocabulary.

    Precedence is explicit: a negative wording, then a UGC recognition
    component, then a NAAC grade, otherwise UNKNOWN. UNKNOWN is a value (the
    caller records it and the transform yields no score), never a zero.
    """
    raw = " ".join(str(value or "").split())
    if not raw:
        return ParsedRecognition(raw=raw, kind="unknown", value="unknown")
    token = raw.casefold()
    if token in _STATUS_TOKENS:
        kind = _STATUS_TOKENS[token]
        transform = None if kind == "unknown" else "recognition_status"
        return ParsedRecognition(raw=raw, kind=kind, value=kind, transform=transform)
    if _NOT_RECOGNISED.search(raw):
        return ParsedRecognition(
            raw=raw,
            kind="unrecognised",
            value="unrecognised",
            transform="recognition_status",
        )
    components = recognition_components(raw)
    if components:
        return ParsedRecognition(
            raw=raw,
            kind="recognised",
            value="recognised",
            transform="recognition_status",
            components=components,
        )
    grade = _grade_in_context(raw)
    if grade is not None:
        return ParsedRecognition(raw=raw, kind="naac_grade", value=grade, transform="naac_grade")
    return ParsedRecognition(raw=raw, kind="unknown", value="unknown")


def grade_token(value: object) -> str | None:
    """The bare NAAC grade a value is (``A``, ``A+``, ``B++``), else ``None``.

    Only a value that is *just* a grade token qualifies: a grade letter inside
    a sentence or a status wording is never read as a grade here. Case and
    printed spacing are normalised exactly like the scoring transform.
    """
    text = " ".join(str(value or "").split())
    match = GRADE_TOKEN.fullmatch(text)
    if match is None:
        return None
    return re.sub(r"\s+", "", match.group("grade")).upper()


def recognition_grade(value: object) -> str | None:
    """The NAAC grade a recognition wording states, or ``None`` for status text.

    Grade wording with context ("Accredited by NAAC with an 'A' Grade") is read
    by the parser; a bare token carries no context word, so it is accepted only
    when the value is the token alone (the whole value of a grade field).
    """
    parsed = parse_recognition_value(value)
    if parsed.kind == "naac_grade":
        return parsed.value
    return grade_token(value)


def recognition_rank(value: object) -> int | None:
    """How one recognition wording reads: 0 status, 1 NAAC grade, None unreadable.

    A real recognition status outranks a NAAC grade: the grade is quality
    evidence, not recognition, and must never shadow the UGC 2(f)/12B/
    Section-III status the institution also prints. The grade stays readable
    when nothing better exists.
    """
    if parse_recognition_value(value).transform == "recognition_status":
        return 0
    if recognition_grade(value) is not None:
        return 1
    return None


def recognition_predicate(predicate: str, value: object) -> str:
    """The predicate a recognition claim belongs to (a grade is not a status).

    A bare grade printed in a recognition slot is the NAAC grade fact: it is
    attributed to the grade predicate so the grade transform can read it and it
    never competes with UGC ``2(f)``/``12B``/Section-III status wording.
    Anything else keeps the predicate the document gave it.
    """
    if predicate in RECOGNITION_PREDICATES and grade_token(value) is not None:
        return NAAC_GRADE_PREDICATE
    return predicate


def raw_recognition_value(claim: Any) -> str:
    """The printed wording behind a claim (qualifier first, legacy value second)."""
    qualifier = getattr(claim, "qualifier", None) or {}
    raw = qualifier.get("raw_value")
    if raw is not None:
        return str(raw)
    return str(getattr(claim, "value", "") or "")


def choose_recognition_claim(
    pools: Sequence[tuple[Sequence[Any], Iterable[str]]],
    *,
    predicate_of: Callable[[Any], str],
    order: Callable[[Any], Any],
    rank: Callable[[Any], int | None],
) -> tuple[Any | None, Any | None]:
    """(best readable claim, best fallback claim) across recognition pools.

    ``pools`` are ``(claims, predicates)`` pairs in priority order (the most
    specific document scope first). Recognition wording accumulates: a pool can
    be unreadable while a later pool still proves recognition, so an unreadable
    claim never ends the walk - it is kept as the fallback and the next claim is
    tried.

    ``rank`` classifies one claim: ``0`` is a real recognition status, ``1`` a
    NAAC grade and ``None`` unreadable. Within and across pools a status
    outranks a grade - a grade is quality evidence, not a recognition status,
    and must never shadow the UGC ``2(f)``/``12B``/Section-III status an
    institution also prints - and a grade still counts when nothing better
    exists.

    The fallback is the highest-priority pool's best claim (by ``order``) so an
    all-unreadable result stays UNKNOWN with a reason that names a real claim
    id, never a bare None.
    """
    fallback: Any | None = None
    grade: Any | None = None
    for claims, predicates in pools:
        for predicate in predicates:
            matches = sorted(
                (claim for claim in claims if predicate_of(claim) == predicate),
                key=order,
                reverse=True,
            )
            if not matches:
                continue
            if fallback is None:
                fallback = matches[0]
            for claim in matches:
                kind = rank(claim)
                if kind == 1:
                    if grade is None:
                        grade = claim
                    continue
                if kind == 0:
                    return claim, fallback
    return grade, fallback


def dedupe_recognition_claims(claims: list[Any]) -> tuple[list[Any], int]:
    """Keep one claim per (predicate, recognition identity) in one extraction.

    An extraction is entity-scoped, so two institution-level recognition claims
    with the same identity are one fact quoted twice (the same NAAC grade from
    two overlapping windows; ``12B`` and ``2(f) & 12B`` after the implication).
    The strongest copy stays -- highest confidence, then earliest span -- and
    the rest are dropped (never stored). Order is preserved. Programme-level
    claims are excluded: two programmes may legitimately print the same status.
    """
    kept: list[Any] = []
    positions: dict[tuple[str, tuple[str, str]], int] = {}
    dropped = 0
    for claim in claims:
        predicate = str(getattr(claim, "predicate", ""))
        if predicate != "accreditation.institution_recognition_status":
            kept.append(claim)
            continue
        parsed = parse_recognition_value(getattr(claim, "value", None))
        key = (predicate, parsed.identity())
        position = positions.get(key)
        if position is None:
            positions[key] = len(kept)
            kept.append(claim)
            continue
        dropped += 1
        incumbent = kept[position]
        if _strength(claim) > _strength(incumbent):
            kept[position] = claim
    return kept, dropped


def _strength(claim: Any) -> tuple[float, int]:
    """Deterministic preference among claims stating the same fact."""
    return (
        float(getattr(claim, "confidence", 0.0) or 0.0),
        -int(getattr(claim, "char_start", 0) or 0),
    )


__all__ = [
    "GRADE_TOKEN",
    "NAAC_GRADE_PREDICATE",
    "RECOGNITION_PREDICATES",
    "ParsedRecognition",
    "RecognitionKind",
    "choose_recognition_claim",
    "dedupe_recognition_claims",
    "grade_token",
    "parse_recognition_value",
    "raw_recognition_value",
    "recognition_components",
    "recognition_grade",
    "recognition_predicate",
    "recognition_rank",
]
