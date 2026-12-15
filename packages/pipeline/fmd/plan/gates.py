"""Document-shape gates applied before extraction (document relevance planning).

Three questions are answered here, none of which the family rules may answer:

``navigation``
    Is this text a navigation/menu page rather than a document? An HTML menu
    read as text is a long run of short label lines (``Examination``,
    ``Results``, ``Contact Us``) with almost no prose and almost no data rows.
    Such a page is a page to follow, never evidence to extract, whatever family
    its URL or a discovery anchor suggested.

``relevance``
    Does the text name an MLT programme? A surgical syllabus, a botany
    syllabus or a board-of-studies member list is a real document, but it is
    not evidence about an MLT programme: extracting it spends model calls to
    produce UNKNOWNs. Programme vocabulary is decisive; subject vocabulary
    (microbiology, pathology, biochemistry) is recorded but never sufficient,
    because every science syllabus teaches those subjects. The gate is optional
    (``config/plan.yaml``); when it is enabled and no programme signal is
    present the planner abstains with a recorded reason instead of deferring to
    extraction.

``programme``
    Does the institution actually run an MLT programme? A document from an
    institution with no programme evidence (no MLT name or programme row, no
    live seat-matrix claim, and no MLT programme printed in the document) is not
    planned for extraction: it abstains with ``no_mlt_programme``. The evidence
    is supplied by the caller (the DB-backed orchestration reads the institution
    graph), so a pure planner run stays inert. A *fresh* institution (no
    programme row and no seat-matrix claim yet) is the one exception: for an
    MLT-relevant document the gate is advisory (``programme_gate=advisory_fresh``
    with a reason), because extraction is the only producer of the name claims
    that create the evidence -- enforcing it there would make its own input
    impossible. Once any programme evidence exists the gate is enforced
    normally.

All gates are pure functions over the supplied text, the institution
evidence and frozen thresholds dataclasses. Vocabulary and thresholds are data:
a deployment can replace them from ``config/plan.yaml`` without a code fork.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from fmd.plan.vocabulary import normalise, source_offset, token_pattern


@dataclass(frozen=True)
class NavigationThresholds:
    """Shape cutoffs for a navigation page (all configurable)."""

    #: Fewer non-empty lines than this cannot be judged: a 3-line fee table is
    #: not a menu, and a short notice is not either.
    min_lines: int = 20
    #: A menu label is short and has few words.
    max_label_words: int = 6
    max_label_chars: int = 60
    #: Share of lines that must look like labels.
    min_label_ratio: float = 0.70
    #: A document has prose; a menu has almost none.
    max_prose_ratio: float = 0.15
    #: Data rows (amounts, codes, phone numbers, addresses) mark a table or a
    #: list, not a menu. The board-of-studies list is exactly this shape.
    max_data_ratio: float = 0.30

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> NavigationThresholds:
        if not values:
            return cls()
        defaults = cls()

        def pick(key: str, default: Any) -> Any:
            value = values.get(key)
            return default if value is None else value

        return cls(
            min_lines=int(pick("min_lines", defaults.min_lines)),
            max_label_words=int(pick("max_label_words", defaults.max_label_words)),
            max_label_chars=int(pick("max_label_chars", defaults.max_label_chars)),
            min_label_ratio=float(pick("min_label_ratio", defaults.min_label_ratio)),
            max_prose_ratio=float(pick("max_prose_ratio", defaults.max_prose_ratio)),
            max_data_ratio=float(pick("max_data_ratio", defaults.max_data_ratio)),
        )


@dataclass(frozen=True)
class NavigationVerdict:
    """Whether a sample is a navigation page, with the metrics that decided it."""

    is_navigation: bool
    signals: dict[str, Any]


def navigation_verdict(
    text: str | None, thresholds: NavigationThresholds | None = None
) -> NavigationVerdict:
    """Classify a text sample as a navigation/menu page.

    A page is navigation when it has enough lines to judge, the lines are
    overwhelmingly short labels, prose is almost absent, and data rows (lines
    carrying digits: amounts, course codes, phone numbers) are a minority. The
    data guard is what keeps a board-of-studies list or a fee table out.
    """
    limits = thresholds or NavigationThresholds()
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if len(lines) < limits.min_lines:
        return NavigationVerdict(False, {"navigation_lines": len(lines)})

    labels = [
        line
        for line in lines
        if len(line) <= limits.max_label_chars
        and len(line.split()) <= limits.max_label_words
        and not line.endswith((".", "!", "?", ";"))
    ]
    data = [line for line in lines if re.search(r"\d", line)]
    prose = [line for line in lines if len(line.split()) > 8 or line.endswith(".")]

    label_ratio = len(labels) / len(lines)
    data_ratio = len(data) / len(lines)
    prose_ratio = len(prose) / len(lines)
    is_navigation = (
        label_ratio >= limits.min_label_ratio
        and prose_ratio <= limits.max_prose_ratio
        and data_ratio <= limits.max_data_ratio
    )
    return NavigationVerdict(
        is_navigation,
        {
            "navigation": int(is_navigation),
            "navigation_lines": len(lines),
            "navigation_label_ratio": round(label_ratio, 3),
            "navigation_prose_ratio": round(prose_ratio, 3),
            "navigation_data_ratio": round(data_ratio, 3),
        },
    )


#: Programme vocabulary for the relevance gate: a document naming one of these
#: is evidence about an MLT programme, however it is shaped. Short acronyms are
#: matched with a left word boundary, so ``mlt`` never fires inside an unrelated
#: word. Dotted abbreviations (``M.L.T.``) are joined before matching
#: (:mod:`fmd.plan.vocabulary`); Devanagari forms are included because the
#: corpus is India-wide and a Hindi syllabus/seat matrix is the same evidence.
#: Every token names the programme itself: a broad faculty word such as
#: ``paramedical`` belongs to the subject list, because a nursing/pharmacy/
#: physiotherapy notice is "paramedical" without being MLT evidence.
DEFAULT_MLT_RELEVANCE_PROGRAMME_TOKENS: tuple[str, ...] = (
    "medical laboratory",
    "medical lab",
    "laboratory technology",
    "laboratory science",
    "laboratory technician",
    "medical technology",
    "clinical laboratory",
    "lab technology",
    "lab technician",
    "mlt",
    "bmlt",
    "dmlt",
    "mls",
    "bmls",
    # Devanagari (Hindi) forms of the same programme vocabulary. Only undotted
    # forms are listed: एम.एल.टी. and बी.एससी. एमएलटी normalise to these.
    "मेडिकल लेबोरेटरी टेक्नोलॉजी",
    "मेडिकल लैब टेक्नोलॉजी",
    "लेबोरेटरी टेक्नोलॉजी",
    "लेबोरेटरी साइंस",
    "मेडिकल टेक्नोलॉजी",
    "क्लिनिकल लेबोरेटरी",
    "मेडिकल लेबोरेटरी",
    "मेडिकल लैब",
    "लेब टेक्नीशियन",
    "एमएलटी",
    "बीएमएलटी",
    "डीएमएलटी",
)

#: Subject vocabulary for the relevance gate: MLT-adjacent disciplines and
#: faculty names that every health-science programme uses. They are recorded as
#: a secondary signal, never decisive: a botany or biochemistry syllabus with
#: "microbiology" on it is not an MLT programme document, and a nursing/
#: pharmacy/physiotherapy notice is "paramedical" without naming MLT.
DEFAULT_MLT_RELEVANCE_SUBJECT_TOKENS: tuple[str, ...] = (
    "paramedical",
    "allied health",
    "pathology",
    "microbiology",
    "haematology",
    "hematology",
    "histopathology",
    "biochemistry",
    "blood bank",
    "transfusion medicine",
    # Devanagari (Hindi) forms of the same subject vocabulary.
    "पैरामेडिकल",
    "पैथोलॉजी",
    "माइक्रोबायोलॉजी",
    "हीमेटोलॉजी",
    "बायोकेमिस्ट्री",
    "ब्लड बैंक",
)


def _token_tuple(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    """Parse a registry token list (YAML list or comma-separated string)."""
    if value is None:
        return default
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(str(token) for token in value if str(token).strip())


@dataclass(frozen=True)
class RelevanceRules:
    """Optional MLT-relevance gate (``config/plan.yaml → phase_b.relevance``).

    The gate reads the whole text the planner supplied: family detection is a
    cover-page decision, but a real placement/curriculum document often names
    the programme only deep in the body, so a prefix window would drop exactly
    the documents the gate exists to keep (drained10 doc 471: first MLT token
    at char 35,473 of 286,996).
    """

    #: Off by default: the gate trades recall for the model calls it saves, so
    #: a deployment opts in explicitly.
    enabled: bool = False
    #: Decisive vocabulary: a document must name at least ``min_hits`` of these.
    programme_tokens: tuple[str, ...] = DEFAULT_MLT_RELEVANCE_PROGRAMME_TOKENS
    #: Secondary vocabulary, recorded but never sufficient on its own.
    subject_tokens: tuple[str, ...] = DEFAULT_MLT_RELEVANCE_SUBJECT_TOKENS
    min_hits: int = 1

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> RelevanceRules:
        if not values:
            return cls()
        defaults = cls()
        enabled = values.get("enabled")
        min_hits = values.get("min_hits")
        return cls(
            enabled=defaults.enabled if enabled is None else bool(enabled),
            programme_tokens=_token_tuple(
                values.get("programme_tokens"), defaults.programme_tokens
            ),
            subject_tokens=_token_tuple(values.get("subject_tokens"), defaults.subject_tokens),
            min_hits=defaults.min_hits if min_hits is None else int(min_hits),
        )


@dataclass(frozen=True)
class RelevanceVerdict:
    """Whether a sample names an MLT programme, with the matching terms.

    ``hits`` are programme terms (the decisive class, counted against
    ``min_hits``); ``subject_hits`` are discipline terms kept for the log.
    ``first_hit_offset`` is the source-text offset of the earliest programme
    hit, recorded so an acceptance (or a refusal) can be traced to a position
    in the document rather than to an opaque boolean.
    """

    enabled: bool
    relevant: bool
    hits: tuple[str, ...]
    subject_hits: tuple[str, ...] = ()
    first_hit_offset: int | None = None

    @property
    def signals(self) -> dict[str, Any]:
        return {
            "relevance_enabled": int(self.enabled),
            "relevance_hits": len(self.hits),
            "relevance_terms": list(self.hits[:5]),
            "relevance_subject_hits": len(self.subject_hits),
            "relevance_subject_terms": list(self.subject_hits[:5]),
            "relevance_first_hit_offset": self.first_hit_offset,
        }


def _matching_tokens(tokens: tuple[str, ...], haystack: str) -> tuple[tuple[str, ...], int | None]:
    """Matched tokens, plus the earliest match offset in ``haystack``."""
    hits: list[str] = []
    first: int | None = None
    for token in tokens:
        if not token.strip():
            continue
        match = token_pattern(token).search(haystack)
        if match is None:
            continue
        hits.append(token)
        if first is None or match.start() < first:
            first = match.start()
    return tuple(hits), first


def relevance_verdict(text: str | None, rules: RelevanceRules | None = None) -> RelevanceVerdict:
    """Decide whether a sample is about an MLT programme (left-boundary, case-folded).

    Programme vocabulary is required; subject vocabulary is reported but never
    makes a document relevant on its own. The whole supplied text is scanned --
    no prefix window -- and the first programme hit's source offset is kept.
    """
    policy = rules or RelevanceRules()
    source = text or ""
    haystack = normalise(source)
    hits, first = _matching_tokens(policy.programme_tokens, haystack)
    subject_hits, _ = _matching_tokens(policy.subject_tokens, haystack)
    return RelevanceVerdict(
        enabled=policy.enabled,
        relevant=len(hits) >= policy.min_hits,
        hits=hits,
        subject_hits=subject_hits,
        first_hit_offset=None if first is None else source_offset(source, first),
    )


#: MLT vocabulary narrow enough to identify a *programme* (not a topic): a
#: document about pathology in general is not proof that the institution runs
#: an MLT programme, while a name or seat matrix that says MLT is.
DEFAULT_MLT_PROGRAMME_TOKENS: tuple[str, ...] = (
    "medical laboratory",
    "medical lab",
    "laboratory technology",
    "laboratory science",
    "clinical laboratory",
    "medical technology",
    "mlt",
    "bmlt",
    "dmlt",
    "mls",
    "bmls",
    # Devanagari programme names (the same normalisation as the relevance
    # vocabulary).
    "मेडिकल लेबोरेटरी",
    "मेडिकल लैब",
    "लेबोरेटरी टेक्नोलॉजी",
    "लेबोरेटरी साइंस",
    "क्लिनिकल लेबोरेटरी",
    "मेडिकल टेक्नोलॉजी",
    "एमएलटी",
    "बीएमएलटी",
    "डीएमएलटी",
    "एमएलएस",
    "बीएमएलएस",
)


@dataclass(frozen=True)
class ProgrammeEvidenceRules:
    """Institution-level programme gate (``config/plan.yaml``).

    A document belongs to an institution, and extraction is only worth its
    model calls when that institution demonstrably runs an MLT programme. The
    gate is enabled by default but inert unless a caller supplies institution
    evidence (the DB-backed orchestration does; pure unit tests do not).
    """

    enabled: bool = True
    tokens: tuple[str, ...] = DEFAULT_MLT_PROGRAMME_TOKENS

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> ProgrammeEvidenceRules:
        if not values:
            return cls()
        defaults = cls()
        enabled = values.get("enabled")
        return cls(
            enabled=defaults.enabled if enabled is None else bool(enabled),
            tokens=_token_tuple(values.get("tokens"), defaults.tokens),
        )


@dataclass(frozen=True)
class ProgrammeEvidence:
    """What the institution graph knows about one institution's programmes.

    ``seat_matrix`` is a live supported seat claim, ``programme_names`` every
    materialised programme name (matched against the MLT vocabulary so an
    out-of-scope row is not silently treated as MLT) and ``institution_name``
    the entity's own name (a "Medical Laboratory Technology Institute" declares
    the programme in its name).
    """

    institution_name: str | None = None
    programme_names: tuple[str, ...] = ()
    seat_matrix: bool = False

    @property
    def has_programme_evidence(self) -> bool:
        """Whether the institution graph already knows a programme.

        A materialised programme row or a live seat-matrix claim is evidence;
        the institution's own name is not (a name can claim a programme the
        institution does not run, and an empty graph must not read as a
        negative). The planner keeps the programme gate advisory while this is
        false: extraction is the only producer of programme names, so enforcing
        the gate against a fresh institution would make its own input
        impossible.
        """
        return bool(self.programme_names) or self.seat_matrix


@dataclass(frozen=True)
class ProgrammeVerdict:
    """Whether an institution shows MLT programme evidence, and which signals."""

    has_mlt: bool
    hits: tuple[str, ...] = ()

    @property
    def signals(self) -> dict[str, Any]:
        return {
            "mlt_programme": int(self.has_mlt),
            "mlt_programme_signals": list(self.hits),
        }


def mlt_programme_verdict(
    evidence: ProgrammeEvidence | None,
    rules: ProgrammeEvidenceRules | None = None,
    *,
    document_text: str | None = None,
) -> ProgrammeVerdict:
    """Decide whether MLT programme evidence exists for this institution.

    Any one registry-fed signal is enough: a live seat-matrix claim, an MLT name
    (institution or materialised programme), or the document's own text naming
    an MLT programme (a syllabus/placement page can print it before any
    programme row exists). No evidence at all is a refusal
    (``has_mlt=False``), never a guess: the caller abstains with a recorded
    reason.
    """
    policy = rules or ProgrammeEvidenceRules()
    if evidence is None:
        return ProgrammeVerdict(has_mlt=False, hits=())
    hits: list[str] = []
    if evidence.seat_matrix:
        hits.append("seat_matrix")
    names = ((evidence.institution_name,) if evidence.institution_name else ()) + tuple(
        evidence.programme_names
    )
    for name in names:
        lowered = normalise(name)
        for token in policy.tokens:
            if token.strip() and token_pattern(token).search(lowered):
                hits.append(f"name:{token}")
    if document_text:
        lowered_text = normalise(document_text)
        for token in policy.tokens:
            if token.strip() and token_pattern(token).search(lowered_text):
                hits.append(f"document:{token}")
    unique = tuple(dict.fromkeys(hits))
    return ProgrammeVerdict(has_mlt=bool(unique), hits=unique)


#: Programme-gate outcome recorded when the institution is fresh (no programme
#: row and no live seat-matrix claim yet). The gate stays advisory instead of
#: refusing on the absence of the very evidence extraction exists to produce;
#: the reason is recorded beside it so the run ledger can count it.
PROGRAMME_GATE_ADVISORY = "advisory_fresh"
PROGRAMME_GATE_FRESH_REASON = "no_programme_evidence_yet"


@dataclass(frozen=True)
class AdmissionVerdict:
    """One post-acquisition admission decision, with the signals that made it.

    ``reason`` is a stable refusal code (``not_mlt_relevant`` /
    ``no_mlt_programme``) or ``None`` when the document is admitted. The signals
    are the two gates' own (relevance hits, subject hits, first hit offset,
    programme evidence) so a refusal is traceable from the run summary alone.
    """

    reason: str | None = None
    signals: dict[str, Any] = field(default_factory=dict)

    @property
    def admitted(self) -> bool:
        return self.reason is None


def programme_gate_verdict(
    evidence: ProgrammeEvidence | None,
    rules: ProgrammeEvidenceRules | None = None,
    *,
    document_text: str | None,
    mlt_relevant: bool,
) -> tuple[str | None, dict[str, Any]]:
    """Institution programme gate: refusal reason (or ``None``) and signals.

    Shared by the planner (Phase A/B) and the extract-time admission gate so the
    advisory exception exists exactly once: a *fresh* institution with no
    programme evidence is allowed for an MLT-relevant document, because
    extraction is the only producer of that evidence. ``None`` evidence (a
    dangling entity, a pure run) keeps the gate inert, never a refusal.
    """
    policy = rules or ProgrammeEvidenceRules()
    if evidence is None or not policy.enabled:
        return None, {}
    verdict = mlt_programme_verdict(evidence, policy, document_text=document_text)
    signals = dict(verdict.signals)
    if verdict.has_mlt:
        return None, signals
    if mlt_relevant and not evidence.has_programme_evidence:
        signals["programme_gate"] = PROGRAMME_GATE_ADVISORY
        signals["programme_gate_reason"] = PROGRAMME_GATE_FRESH_REASON
        return None, signals
    return "no_mlt_programme", signals


@dataclass(frozen=True)
class AdmissionPolicy:
    """Text-level admission gates applied to every acquired document.

    The planner's own two verdicts (:func:`relevance_verdict`,
    :func:`mlt_programme_verdict`) re-run against the *acquired* text instead of
    a planning sample, so a document Phase A linked from URL evidence alone is
    still checked before any model call. This is not a second decision brain:
    it is the same vocabulary and the same rules, fed the full text.

    ``programme_evidence`` is the DB-backed institution graph (the planner's
    provider); without it the programme gate stays inert, exactly as it does in
    a pure planner run.
    """

    relevance: RelevanceRules = field(default_factory=RelevanceRules)
    programme: ProgrammeEvidenceRules = field(default_factory=ProgrammeEvidenceRules)
    programme_evidence: Callable[[int], ProgrammeEvidence | None] | None = None

    @classmethod
    def from_config(
        cls,
        plan_config: Any | None,
        *,
        programme_evidence: Callable[[int], ProgrammeEvidence | None] | None = None,
    ) -> AdmissionPolicy:
        """Read the gate rules from ``config/plan.yaml`` (``phase_b`` section)."""
        phase_b = getattr(plan_config, "phase_b", None)
        return cls(
            relevance=RelevanceRules.from_mapping(getattr(phase_b, "relevance", None)),
            programme=ProgrammeEvidenceRules.from_mapping(
                getattr(phase_b, "programme_evidence", None)
            ),
            programme_evidence=programme_evidence,
        )

    def verdict(self, text: str | None, *, entity_id: int | None) -> AdmissionVerdict:
        """Relevance, then programme, on the full acquired text.

        Same order and same exceptions as the planner: programme vocabulary is
        decisive for relevance (subject terms are recorded, never sufficient),
        and a *fresh* institution with no programme evidence keeps the
        programme gate advisory for an MLT-relevant document.
        """
        signals: dict[str, Any] = {}
        mlt_relevant = False
        if text and self.relevance.enabled:
            relevance = relevance_verdict(text, self.relevance)
            signals.update(relevance.signals)
            if not relevance.relevant:
                return AdmissionVerdict("not_mlt_relevant", signals)
            mlt_relevant = True
        if entity_id is not None and self.programme_evidence is not None:
            institution = self.programme_evidence(int(entity_id))
            reason, gate_signals = programme_gate_verdict(
                institution,
                self.programme,
                document_text=text,
                mlt_relevant=mlt_relevant,
            )
            signals.update(gate_signals)
            if reason is not None:
                return AdmissionVerdict(reason, signals)
        return AdmissionVerdict(None, signals)


__all__ = [
    "DEFAULT_MLT_PROGRAMME_TOKENS",
    "DEFAULT_MLT_RELEVANCE_PROGRAMME_TOKENS",
    "DEFAULT_MLT_RELEVANCE_SUBJECT_TOKENS",
    "PROGRAMME_GATE_ADVISORY",
    "PROGRAMME_GATE_FRESH_REASON",
    "AdmissionPolicy",
    "AdmissionVerdict",
    "NavigationThresholds",
    "NavigationVerdict",
    "ProgrammeEvidence",
    "ProgrammeEvidenceRules",
    "ProgrammeVerdict",
    "RelevanceRules",
    "RelevanceVerdict",
    "mlt_programme_verdict",
    "navigation_verdict",
    "programme_gate_verdict",
    "relevance_verdict",
]
