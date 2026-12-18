"""Document planner: family + entity for one fetched document (brief §6, §9, §10).

The planner is a pure-ish decision stage over an existing document row. It never
fetches, never writes (except through :func:`persist_plan`) and never invents an
id: an entity link is either produced by :func:`fmd.er.resolve` in its accept
band (or by an authoritative manual alias) or left NULL for review.

Registry first: if the source entry declares ``extraction_family`` (under
``params``), that family is used as-is -- unless the declaration is scoped by
``params.extraction_family_url_patterns``, in which case it only applies to
document URLs matching one of those patterns. Heuristics run for sources that
do not declare a family *for this document*; their signals are the data in
:mod:`fmd.plan.rules`. A scoped-out declaration falls through to detection,
never to a default family.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fmd.discover.base import params_from_source
from fmd.domains import document_host
from fmd.er.config import ERConfig
from fmd.er.service import resolve
from fmd.er.types import Alias, EntityCandidate, Mention, Resolution
from fmd.extract.schemas import FAMILIES
from fmd.plan.duplicates import duplicate_reason
from fmd.plan.gates import (
    MLT_RELEVANCE_AMBIGUOUS,
    NavigationThresholds,
    ProgrammeEvidence,
    ProgrammeEvidenceRules,
    RelevanceRules,
    navigation_verdict,
    programme_gate_verdict,
    relevance_verdict,
)
from fmd.plan.mentions import collect_mentions
from fmd.plan.roles import (
    ROLE_EVIDENCE,
    ROLE_NAVIGATION,
    document_kind_from_structure,
    family_hints_from_structure,
    is_extractable_role,
    role_for,
)
from fmd.plan.rules import (
    DEFAULT_RULES,
    PlanRules,
    detect_family,
    document_scope,
    non_programme_shape,
    normalise,
    programme_table_rows,
    score_families,
)

PlanState = Literal[
    "planned", "linked", "needs_review", "abstained", "not_applicable", "defer_for_text"
]
# "semantic" (wave v1-w5): a model-proposed admission that survived the
# quoted-evidence contract (fmd.plan.semantic); never set by the rules chain.
FamilySource = Literal["registry", "reference", "heuristic", "none", "semantic"]
Phase = Literal["a", "b"]

#: Migration 0003's ``documents.plan_state`` is a closed set that predates the
#: two-phase planner (``defer_for_text``). Migrations are out of this
#: workstream's scope, so the precise state is carried in ``plan_reason`` and the
#: row keeps the DB-safe value. Phase B overwrites both when text arrives.
PERSISTED_PLAN_STATES = {"defer_for_text": "planned"}

#: Reasons are stable codes, never prose: the run ledger and review queue filter them.
ABSTAIN_CODES = (
    "family_undetected",
    # Phase B read the acquired text and no family matched: the reason names
    # the evidence that was actually consumed.
    "family_undetected_text",
    # Phase B acquired pages but there was no readable (born-digital) text.
    "family_undetected_no_text",
    # The text was read and its cover names a document shape no family can
    # ever classify (hostel rules, code of conduct, gazette, ...). The shape
    # itself is recorded in ``signals['non_programme_shape']``.
    "not_programme_evidence",
    # The text was read and named no family, and the bounded attempts at the
    # same text digest and planner version are spent (orchestrate.retry).
    "family_undetected_exhausted",
    "ambiguous_family",
    "institution_scope_document",
    "multi_programme_document",
    "entity_undetected",
    "entity_unresolved",
    "entity_ambiguous",
    "not_mlt_relevant",
    "mlt_relevance_ambiguous",
    "no_mlt_programme",
)

#: Plan reason for a read document whose cover names a shape no family can
#: classify (hostel rules, a code of conduct, a gazette, ...). The specific
#: shape is recorded in ``signals['non_programme_shape']``.
NOT_PROGRAMME_EVIDENCE = "not_programme_evidence"

DEFER_CODE = "defer_for_text"

#: Registry param that scopes a source's ``extraction_family`` to URL regexes.
FAMILY_URL_PATTERNS_PARAM = "extraction_family_url_patterns"


@dataclass(frozen=True)
class PhaseThresholds:
    """The configured cutoffs for one planning run (values from ``plan.yaml``)."""

    phase_a_min_score: float
    phase_a_margin: float
    acquire_floor: float
    phase_b_min_score: float
    phase_b_margin: float
    text_sample_chars: int
    max_headings: int
    #: Distinct matched tokens a family needs before it is declared (rules.py).
    min_independent_signals: int
    #: Text-shape cutoffs for navigation/menu pages (gates.py).
    navigation: NavigationThresholds
    #: Optional MLT-relevance gate (gates.py); disabled unless configured.
    relevance: RelevanceRules
    #: Institution-level programme gate (gates.py); inert without evidence.
    programme_evidence: ProgrammeEvidenceRules
    #: Recurrence count before a recurring token counts (rules.py W5).
    recurring_min: int
    #: Table rows needed before a prospectus resolves to fee/seat (rules.py W5).
    table_min_rows: int

    @property
    def text_window_chars(self) -> int:
        """The widest text window one planning read keeps.

        The relevance gate reads everything the caller supplied, so with the
        gate enabled there is no window (``0``) and the stages read the whole
        text; entity mentions read the same widest window. With the gate
        disabled the cover sample is all any planning read needs.
        """
        return 0 if self.relevance.enabled else self.text_sample_chars

    @classmethod
    def from_config(cls, config: Any | None, rules: PlanRules) -> PhaseThresholds:
        weights = rules.weights
        if config is None:
            return cls(
                phase_a_min_score=weights.min_score,
                phase_a_margin=weights.margin,
                acquire_floor=weights.min_score / 3,
                phase_b_min_score=weights.min_score,
                phase_b_margin=weights.margin,
                text_sample_chars=4000,
                max_headings=8,
                min_independent_signals=weights.min_independent_signals,
                navigation=NavigationThresholds(),
                relevance=RelevanceRules(),
                programme_evidence=ProgrammeEvidenceRules(),
                recurring_min=weights.recurring_min,
                table_min_rows=weights.table_min_rows,
            )
        phase_a = config.phase_a
        phase_b = config.phase_b
        return cls(
            phase_a_min_score=float(phase_a.min_score),
            phase_a_margin=float(phase_a.margin),
            acquire_floor=float(phase_a.acquire_floor),
            phase_b_min_score=float(phase_b.min_score),
            phase_b_margin=float(phase_b.margin),
            text_sample_chars=int(phase_b.text_sample_chars),
            max_headings=int(phase_b.max_headings),
            # New keys are optional in plan.yaml (the typed config allows
            # extras); a missing key falls back to the rule defaults.
            min_independent_signals=int(
                getattr(phase_b, "min_independent_signals", 0) or weights.min_independent_signals
            ),
            navigation=NavigationThresholds.from_mapping(getattr(phase_b, "navigation", None)),
            relevance=RelevanceRules.from_mapping(getattr(phase_b, "relevance", None)),
            programme_evidence=ProgrammeEvidenceRules.from_mapping(
                getattr(phase_b, "programme_evidence", None)
            ),
            recurring_min=int(getattr(phase_b, "recurring_min", 0) or weights.recurring_min),
            table_min_rows=int(getattr(phase_b, "table_min_rows", 0) or weights.table_min_rows),
        )


class _PlanModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EntityCandidatePlan(_PlanModel):
    """One candidate the ER service considered, kept for the review queue."""

    entity_id: int | None = None
    canonical_name: str
    score: float = 0.0
    band: str = "adjudicate"
    decided_by: str = "none"


class DocumentPlan(_PlanModel):
    """What extraction is allowed to do with a document, and why."""

    family: str | None = None
    family_source: FamilySource = "none"
    entity_id: int | None = None
    entity_candidates: list[EntityCandidatePlan] = Field(default_factory=list)
    confidence: float = 0.0
    abstain_reason: str | None = None
    #: Why a Phase A document needs text before it can be accepted. ``None`` on
    #: every non-deferred state.
    defer_reason: str | None = None
    state: PlanState = "abstained"
    #: Migration 0004: a non-evidence role is ``not_applicable``, not a failure.
    role: str = ROLE_EVIDENCE
    #: Migration 0016: the file-name shape ("naac_grade_sheet", "ugc_recognition",
    #: ...) persisted as ``documents.kind`` and handed to extraction so a field
    #: the kind cannot carry abstains as ``not_requested``, not ``not_in_source``.
    document_kind: str | None = None
    signals: dict[str, Any] = Field(default_factory=dict)

    @property
    def needs_review(self) -> bool:
        return self.state == "needs_review"

    @property
    def deferred(self) -> bool:
        return self.state == "defer_for_text"

    @property
    def extractable(self) -> bool:
        return self.family is not None and self.entity_id is not None and self.state == "linked"

    @property
    def persisted_state(self) -> str:
        """The value safe for ``documents.plan_state`` (migration 0003)."""
        return PERSISTED_PLAN_STATES.get(self.state, self.state)

    @property
    def persisted_reason(self) -> str | None:
        if self.deferred:
            return DEFER_CODE
        return self.abstain_reason or self.defer_reason

    @property
    def not_applicable(self) -> bool:
        return self.state == "not_applicable"

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass(frozen=True)
class FamilyPlausibility:
    """Cheap pre-conversion verdict: can any signal already name a family?

    ``signal`` is the first cheap signal that fired (``source_family``,
    ``reference_family``, ``url``, ``structure_hint``, ``text``,
    ``text_ambiguous`` or ``text_mlt``); ``signals`` records every signal that
    was checked, including the ones that did not fire, so a skip is auditable
    rather than silent.
    """

    plausible: bool
    signal: str | None
    signals: dict[str, Any]


def abstention_reason(plan: DocumentPlan) -> str | None:
    return plan.abstain_reason


def family_url_patterns(source: Any) -> tuple[str, ...]:
    """URL regexes that scope a source's ``extraction_family`` (registry data).

    Read from ``params.extraction_family_url_patterns``; empty means the
    declaration is not scoped and applies to every document of the source.
    """
    if source is None:
        return ()
    raw = params_from_source(source).get(FAMILY_URL_PATTERNS_PARAM) or ()
    return tuple(value for value in (str(item).strip() for item in raw) if value)


def _url_in_scope(url: str | None, patterns: Sequence[str]) -> bool:
    """Whether ``url`` matches one of the scoping patterns.

    No patterns means no scope (everything matches). A scoped declaration
    without a URL cannot be shown to apply, so it does not (never a fallback).
    """
    if not patterns:
        return True
    if not url:
        return False
    return any(re.search(pattern, url, re.IGNORECASE) for pattern in patterns)


def declared_family(source: Any, url: str | None = None) -> str | None:
    """The family a registry entry declares for ``url``, or ``None``.

    Accepts a pydantic ``Source``, a seeded ``SourceRecord`` (params nested under
    ``config``) or a raw mapping, via :func:`params_from_source`. When the entry
    scopes its declaration with ``params.extraction_family_url_patterns``, the
    family is returned only for a URL matching one of the patterns; every other
    document gets ``None`` so the planner's own detection decides.
    """
    if source is None:
        return None
    params = params_from_source(source)
    value = params.get("extraction_family")
    if value is None:
        value = getattr(source, "extraction_family", None)
    if not isinstance(value, str) or not value.strip():
        return None
    if not _url_in_scope(url, family_url_patterns(source)):
        return None
    return value.strip()


class DocumentPlanner:
    def __init__(
        self,
        *,
        entities: Any | None = None,
        aliases: Any | None = None,
        institution_domains: Any | None = None,
        er_config: ERConfig | None = None,
        rules: PlanRules = DEFAULT_RULES,
        router: Any | None = None,
        max_mentions: int = 8,
        use_embeddings: bool = False,
        candidates_provider: Callable[[], Sequence[EntityCandidate]] | None = None,
        plan_config: Any | None = None,
        programme_evidence: Callable[[int], ProgrammeEvidence | None] | None = None,
    ) -> None:
        self.entities = entities
        self.aliases = aliases
        #: Optional domain -> entity hint (institution_domains). A host that
        #: maps to exactly one institution is reference provenance: the plan
        #: links that entity (``entity_source=institution_domains``) the same
        #: way crawl links a discovered ref. A tie between institutions is not
        #: guessed: ER runs as before. An explicit entity on the document
        #: always wins. When absent, nothing is invented.
        self.institution_domains = institution_domains
        self.rules = rules
        self.plan_config = plan_config
        self.thresholds = PhaseThresholds.from_config(plan_config, rules)
        self.router = router
        self.max_mentions = max_mentions
        self.candidates_provider = candidates_provider
        #: Institution-level programme evidence (DB-backed runs supply it; a
        #: pure planner test leaves it None and the gate stays inert).
        self.programme_evidence = programme_evidence
        base = er_config or ERConfig()
        # Planning runs inside crawl/extract: it must be reproducible offline, so
        # embeddings are opt-in even when the registry enables them for ER merges.
        if not use_embeddings and base.similarity.use_embeddings:
            base = base.model_copy(
                update={"similarity": base.similarity.model_copy(update={"use_embeddings": False})}
            )
        self.er_config = base

    # ------------------------------------------------------------------ planning
    def plan(
        self,
        document: Any,
        *,
        source: Any | None = None,
        family_hint: str | None = None,
        entity_id_hint: int | None = None,
        text_sample: str | None = None,
        anchor_text: str | None = None,
        role: str | None = None,
        phase: Phase | None = None,
    ) -> DocumentPlan:
        url = str(getattr(document, "url", "") or "")
        resolved_phase: Phase = phase or ("b" if text_sample is not None else "a")
        resolved_role = role or role_for(
            url=url,
            source=source,
            family=family_hint or declared_family(source, url=url),
        )
        if not is_extractable_role(resolved_role):
            # Inventory and navigation were never extraction candidates. This is
            # an answer, not an abstention: it must never be bucketed as
            # ``family_undetected``.
            return DocumentPlan(
                role=resolved_role,
                state="not_applicable",
                confidence=0.0,
                signals={"role": resolved_role},
            )

        sample = None
        relevance_sample = None
        mention_sample = None
        if resolved_phase == "b":
            text = text_sample or ""
            sample = text[: self.thresholds.text_sample_chars]
            # The relevance gate reads the whole supplied text: family detection
            # is a cover-page decision, but programme vocabulary often appears
            # only deeper in a real placement/curriculum document.
            relevance_sample = text
            # Entity mentions read the planner's widest window: the institution
            # is often named in a header/footer past the cover sample.
            mention_sample = (
                text[: self.thresholds.text_window_chars]
                if self.thresholds.text_window_chars
                else text
            )

        if sample:
            # A menu page read as text is navigation, whatever the URL or a
            # discovery anchor suggested: it is a page to follow, not evidence.
            navigation = navigation_verdict(sample, self.thresholds.navigation)
            if navigation.is_navigation:
                return DocumentPlan(
                    role=ROLE_NAVIGATION,
                    state="not_applicable",
                    confidence=0.0,
                    signals={
                        "role": ROLE_NAVIGATION,
                        "phase": resolved_phase,
                        **navigation.signals,
                    },
                )

        family, family_source, family_conf, signals, family_reason = self._family(
            url=url,
            source=source,
            family_hint=family_hint,
            text_sample=sample,
            anchor_text=anchor_text,
            phase=resolved_phase,
            content_type=getattr(document, "content_type", None),
        )
        signals["phase"] = resolved_phase
        if resolved_phase == "b" and family is None and family_reason == "family_undetected":
            # The bare code cannot tell "there was no text to read" from "the
            # text was read and named nothing". Both are recorded honestly:
            # the first is an acquisition gap (OCR may still help), the second
            # is a rule-coverage gap. A cover that names a non-programme shape
            # (hostel rules, a code of conduct, a gazette) is neither: no
            # family was ever expected, and the shape is the answer.
            shape = non_programme_shape(sample, rules=self.rules)
            if shape is not None:
                signals["non_programme_shape"] = shape
                family_reason = NOT_PROGRAMME_EVIDENCE
            else:
                family_reason = (
                    "family_undetected_text"
                    if (sample or "").strip()
                    else "family_undetected_no_text"
                )

        # Whether the document itself passed the MLT-relevance gate. Only such a
        # document may treat a fresh institution's missing programme evidence
        # as "not known yet" instead of "no".
        # Institution evidence is read before the relevance gate: a document
        # from a known health-sciences institution may be admitted on that
        # evidence even when it never prints an MLT programme token.
        institution_hint = None if entity_id_hint is not None else self.institution_entity(document)
        institution_id = entity_id_hint if entity_id_hint is not None else institution_hint
        mlt_relevant = False
        if relevance_sample and family is not None and self.thresholds.relevance.enabled:
            # Optional MLT-relevance gate: a real document that is not about an
            # MLT programme is parked for review here, before any model call is
            # spent. Programme vocabulary is decisive; subject vocabulary is
            # sufficient only for institution-scoped families or health-science
            # institutions (the verdict records which class admitted it).
            relevance = relevance_verdict(
                relevance_sample,
                self.thresholds.relevance,
                family=family,
                institution_name=self._institution_name(institution_id),
            )
            signals.update(relevance.signals)
            if not relevance.relevant:
                # Ambiguous (no decisive signal and no institution-scoped
                # family) is a question for a human, not a terminal answer:
                # park it. An institution-scoped family that matched no subject
                # at all stays a plain, countable abstention.
                ambiguous = relevance.ambiguous
                return DocumentPlan(
                    family=family,
                    family_source=family_source,
                    # The refusal is about relevance, not identity: the entity
                    # the document was served from stays recorded (it is
                    # durable reference provenance, and a later pass must not
                    # lose it just because this gate said no).
                    entity_id=institution_id,
                    confidence=0.0,
                    abstain_reason=MLT_RELEVANCE_AMBIGUOUS if ambiguous else "not_mlt_relevant",
                    state="needs_review" if ambiguous else "abstained",
                    role=resolved_role,
                    signals=signals,
                )
            # The document itself carries an MLT signal: the programme gate may
            # treat a fresh institution's missing evidence as "not known yet".
            mlt_relevant = True

        candidate_plans: list[EntityCandidatePlan] = []
        entity_id: int | None = None
        entity_score = 0.0
        entity_reason: str | None = None

        if entity_id_hint is not None:
            # An explicit entity (discovery/inventory reference or a stored
            # decision) is authoritative: the domain hint is not consulted.
            entity_id = int(entity_id_hint)
            entity_score = 1.0
            signals["entity_source"] = "reference"
        elif institution_hint is not None:
            # The institution graph maps this document's host to exactly one
            # institution (no tie): that is reference provenance, the same
            # identity crawl stamps on discovered refs, not an ER guess. A
            # document that mentions many colleges cannot talk ER out of the
            # institution that owns the host it is served from.
            entity_id = int(institution_hint)
            entity_score = 1.0
            signals["entity_source"] = "institution_domains"
            signals["entity_hint_source"] = "institution_domains"
            signals["entity_hint_id"] = institution_hint
            signals["entity_hint_accepted"] = True
        else:
            entity_id, entity_score, candidate_plans, entity_reason = self._resolve_entity(
                document,
                text_sample=mention_sample if resolved_phase == "b" else None,
                anchor_text=anchor_text,
                max_mentions=self.thresholds.max_headings
                if resolved_phase == "b"
                else self.max_mentions,
            )

        if (
            family is not None
            and entity_id is not None
            and self.programme_evidence is not None
            and self.thresholds.programme_evidence.enabled
        ):
            # Institution-level gate: a document from an institution with no
            # MLT programme evidence is not worth a model call, however
            # document-shaped it is. It abstains with a recorded reason (never
            # 0/50 and never a silent drop), so the run ledger can count it.
            # The one exception is a fresh institution with no programme
            # evidence at all: the gate is advisory there (see below), because
            # otherwise it would block the extraction that creates its input.
            institution = self.programme_evidence(int(entity_id))
            refusal, gate_signals = programme_gate_verdict(
                institution,
                self.thresholds.programme_evidence,
                # Same wide window as the relevance gate: a real document
                # often names the programme past the cover sample. Phase A
                # has no text yet, and a Phase B document can have an empty
                # sample (a scanned page with no OCR text); in both cases
                # the URL and anchor are all the evidence there is, and a
                # syllabus URL naming MLT must not be gated out.
                document_text=relevance_sample or f"{url} {anchor_text or ''}",
                mlt_relevant=mlt_relevant,
            )
            signals.update(gate_signals)
            if refusal is not None:
                return DocumentPlan(
                    family=family,
                    family_source=family_source,
                    entity_id=entity_id,
                    entity_candidates=candidate_plans,
                    confidence=0.0,
                    abstain_reason=refusal,
                    state="abstained",
                    role=resolved_role,
                    document_kind=document_kind_from_structure(
                        url=url,
                        content_type=getattr(document, "content_type", None),
                        source=source,
                    ),
                    signals=signals,
                )

        best_score = float(signals.get("best_score", family_conf))
        if resolved_phase == "a":
            if family is None:
                # A plausible-but-unclear URL is exactly what text acquisition
                # is for. Below the floor it is noise: abstain and spend nothing.
                if best_score > 0.0 and best_score >= self.thresholds.acquire_floor:
                    state: PlanState = "defer_for_text"
                    defer_reason = family_reason or "family_undetected"
                    abstain_reason = defer_reason
                    confidence = round(best_score, 6)
                else:
                    state = "needs_review" if family_reason == "ambiguous_family" else "abstained"
                    defer_reason = None
                    abstain_reason = family_reason
                    confidence = round(best_score, 6)
            elif entity_id is not None:
                state = "linked"
                defer_reason = None
                abstain_reason = None
                confidence = round(min(family_conf, entity_score), 6)
            else:
                # Family known from registry/URL, entity only readable in text.
                state = "defer_for_text"
                defer_reason = entity_reason or "entity_undetected"
                abstain_reason = defer_reason
                confidence = round(family_conf, 6)
                if family_source not in ("registry", "reference"):
                    # A heuristic family must not be replayed as if discovery had
                    # declared it: Phase B text is allowed to outrank it.
                    signals["tentative_family"] = family
                    family = None
                    family_source = "none"
        else:
            if family is None:
                state = "needs_review" if family_reason == "ambiguous_family" else "abstained"
                defer_reason = None
                abstain_reason = family_reason
                confidence = round(best_score, 6)
            elif entity_id is not None:
                state = "linked"
                defer_reason = None
                abstain_reason = None
                confidence = round(min(family_conf, entity_score), 6)
            elif entity_reason == "entity_ambiguous":
                state = "needs_review"
                defer_reason = None
                abstain_reason = entity_reason
                confidence = round(family_conf * 0.5, 6)
            else:
                state = "abstained"
                defer_reason = None
                abstain_reason = entity_reason or "entity_undetected"
                confidence = round(family_conf * 0.5, 6)

        return DocumentPlan(
            family=family,
            family_source=family_source,
            entity_id=entity_id,
            entity_candidates=candidate_plans,
            confidence=confidence,
            abstain_reason=abstain_reason,
            defer_reason=defer_reason,
            state=state,
            role=resolved_role,
            document_kind=document_kind_from_structure(
                url=url,
                content_type=getattr(document, "content_type", None),
                source=source,
            ),
            signals=signals,
        )

    # ------------------------------------------------------------------ internals
    def plausible_family(
        self,
        document: Any,
        *,
        source: Any | None = None,
        family_hint: str | None = None,
        text_sample: str | None = None,
        anchor_text: str | None = None,
        content_type: str | None = None,
    ) -> FamilyPlausibility:
        """Cheap pre-conversion check: does any signal name a target family?

        Phase B used to convert every deferred document before asking whether
        anything suggested a family, so scans of hostel rules, pay matrices and
        grievance policies were OCR'd and then abstained. This check reads only
        the signals that are free before conversion:

        * the registry declaration for this URL (``extraction_family``, when its
          optional URL scope matches),
        * a stored reference family hint (discovery/inventory),
        * the URL's own family tokens or filename shape,
        * the born-digital T0 text, when the caller already has it: a family
          the text names, or MLT programme vocabulary (a real MLT document is
          worth converting even before its family rules fire).

        It never converts, never writes and never marks a document
        ``not_applicable``: no plausible family means "keep it for a future
        signal", not "discard it".
        """
        url = str(getattr(document, "url", "") or "")
        content = content_type or getattr(document, "content_type", None)
        signals: dict[str, Any] = {}

        declared = declared_family(source, url=url)
        signals["source_family"] = declared
        if declared:
            return FamilyPlausibility(True, "source_family", signals)

        hint = str(family_hint).strip() if family_hint else None
        signals["reference_family"] = hint
        if hint:
            return FamilyPlausibility(True, "reference_family", signals)

        ranked = score_families(url=url, rules=self.rules)
        top = ranked[0] if ranked else None
        signals["url_best_family"] = top.family if top is not None else None
        signals["url_best_score"] = top.score if top is not None else 0.0
        if top is not None and top.score > 0:
            return FamilyPlausibility(True, "url", signals)

        hints = self._structure_hints(url=url, content_type=content, source=source)
        signals["structure_hints"] = list(hints)
        if hints:
            return FamilyPlausibility(True, "structure_hint", signals)

        text = (text_sample or "").strip()
        if not text:
            return FamilyPlausibility(False, None, signals)
        window = text[: self.thresholds.text_sample_chars]
        family, score, detected, reason = detect_family(
            text_sample=window,
            rules=self.rules,
            min_score=self.thresholds.phase_b_min_score,
            margin=self.thresholds.phase_b_margin,
            min_independent_signals=self.thresholds.min_independent_signals,
            recurring_min=self.thresholds.recurring_min,
            table_min_rows=self.thresholds.table_min_rows,
        )
        signals["text_family"] = family
        signals["text_score"] = score
        signals["text_reason"] = reason
        if family is not None:
            return FamilyPlausibility(True, "text", signals)
        if reason == "ambiguous_family":
            # The text named more than one candidate (or one token through
            # several channels): there IS family evidence, it is just not
            # decisive yet. More text may settle it; converting is plausible.
            return FamilyPlausibility(True, "text_ambiguous", signals)
        relevance = relevance_verdict(text, self.thresholds.relevance)
        signals["text_mlt_terms"] = list(relevance.hits[:5])
        if relevance.hits:
            return FamilyPlausibility(True, "text_mlt", signals)
        return FamilyPlausibility(False, None, signals)

    def _scope_gate(
        self,
        family: str | None,
        family_source: FamilySource,
        score: float,
        signals: dict[str, Any],
        reason: str | None,
        *,
        sample: str | None,
    ) -> tuple[str | None, FamilySource, float, dict[str, Any], str | None]:
        """Keep one family only when the document's own scope can satisfy it.

        Content gate, Phase B only (Phase A has no text to read). A
        registry-declared family is never reconsidered. An institution-level
        report may only carry an institution-scoped family; a multi-programme
        document that prints programme-labelled numeric rows may not carry a
        family whose schema cannot attribute a value to one programme.
        """
        if sample is None or family_source == "registry":
            return family, family_source, score, signals, reason
        scope = document_scope(sample, rules=self.rules)
        signals["document_scope"] = scope
        if scope == "institution":
            if family not in self.rules.scope.institution_families:
                ranked = score_families(
                    text_sample=sample,
                    rules=self.rules,
                    recurring_min=self.thresholds.recurring_min,
                )
                # The best-scoring institution-scoped family, not the first
                # declared one: placement and accreditation both describe the
                # institution, and the document's own text decides between them.
                target = next(
                    (
                        item
                        for item in ranked
                        if item.family in self.rules.scope.institution_families
                    ),
                    None,
                )
                if target is not None and target.score > 0:
                    signals["scope_gate"] = "institution_report"
                    if family is not None:
                        signals["scope_gated_family"] = family
                    return target.family, "heuristic", target.score, signals, None
                if family is not None:
                    signals["scope_gate"] = "institution_report_abstain"
                    signals["scope_gated_family"] = family
                    return None, "none", score, signals, "institution_scope_document"
            return family, family_source, score, signals, reason
        if (
            scope == "multi_programme"
            and family is not None
            and family not in self.rules.scope.programme_attributable
        ):
            rows = programme_table_rows(sample)
            signals["programme_table_rows"] = rows
            if rows >= self.rules.scope.multi_programme_min_rows:
                signals["scope_gate"] = "multi_programme"
                signals["scope_gated_family"] = family
                return None, "none", score, signals, "multi_programme_document"
        return family, family_source, score, signals, reason

    def _structure_hints(
        self, *, url: str, content_type: str | None, source: Any | None
    ) -> tuple[str, ...]:
        """Filename-shape family hints (roles.py); document structure only."""
        return family_hints_from_structure(url=url, content_type=content_type, source=source)

    def _family(
        self,
        *,
        url: str,
        source: Any | None,
        family_hint: str | None,
        text_sample: str | None,
        anchor_text: str | None,
        phase: Phase,
        content_type: str | None = None,
    ) -> tuple[str | None, FamilySource, float, dict[str, Any], str | None]:
        registry_family = declared_family(source, url=url)
        declared = registry_family
        if declared is None and family_hint:
            declared = str(family_hint).strip() or None
            family_source: FamilySource = "reference"
        else:
            family_source = "registry" if declared else "none"

        # Document-structure hints are the weakest tier: recorded on every
        # decision, used only when registry, text and URL token evidence are
        # all silent. A declared family is never reconsidered by them.
        hints = self._structure_hints(url=url, content_type=content_type, source=source)
        signals: dict[str, Any] = {"structure_hints": list(hints)}
        scopes = family_url_patterns(source)
        if scopes:
            # Honest accounting: the registry declaration was URL-scoped and
            # this document did or did not match it. Unmatched documents are
            # decided by their own text/URL evidence, never by a default.
            signals["declared_family_scope"] = "url_matched" if registry_family else "url_unmatched"

        if declared:
            if declared not in FAMILIES:
                # A registry/ref typo must fail loudly: extracting against an
                # unknown schema would either crash or fabricate a family.
                return None, family_source, 0.0, signals, f"unsupported_family:{declared}"
            # Precedence invariant: a declared family is never reconsidered,
            # downgraded or replaced by later text evidence. A *reference* hint
            # (discovery anchor) is not a declaration and still meets the
            # content scope gate below.
            signals["declared"] = declared
            return self._scope_gate(declared, family_source, 1.0, signals, None, sample=text_sample)

        if phase == "b":
            # Phase B reads text only. The URL was Phase A's evidence; letting it
            # vote again would let a stale URL token outrank the document text.
            family, score, detected, reason = detect_family(
                url="",
                anchor_text=None,
                text_sample=text_sample,
                rules=self.rules,
                min_score=self.thresholds.phase_b_min_score,
                margin=self.thresholds.phase_b_margin,
                min_independent_signals=self.thresholds.min_independent_signals,
                recurring_min=self.thresholds.recurring_min,
                table_min_rows=self.thresholds.table_min_rows,
            )
            signals.update(detected)
            signals["phase_b_score"] = score
            if family is not None:
                return self._scope_gate(
                    family, "heuristic", score, signals, None, sample=text_sample
                )
            # Text found nothing: Phase A URL evidence is the weaker fallback.
            url_family, url_score, url_signals, url_reason = detect_family(
                url=url,
                anchor_text=anchor_text,
                rules=self.rules,
                min_score=self.thresholds.phase_a_min_score,
                margin=self.thresholds.phase_a_margin,
                min_independent_signals=self.thresholds.min_independent_signals,
            )
            signals.update({f"phase_a_{k}": v for k, v in url_signals.items()})
            if url_family is not None:
                signals["fallback"] = "phase_a_url"
                return self._scope_gate(
                    url_family, "heuristic", url_score, signals, None, sample=text_sample
                )
            # URL token evidence is silent too (or below its floor): the
            # filename shape is the last, weakest tier. One hinted family is an
            # answer; two are a refusal, never a guess.
            if len(hints) == 1 and (url_reason or "family_undetected") == "family_undetected":
                signals["fallback"] = "structure_hint"
                signals["structure_family"] = hints[0]
                return self._scope_gate(
                    hints[0],
                    "heuristic",
                    self.rules.weights.structure,
                    signals,
                    None,
                    sample=text_sample,
                )
            if len(hints) > 1:
                signals["structure_hints_ambiguous"] = 1
            signals["best_score"] = score
            return self._scope_gate(
                None,
                "none",
                score,
                signals,
                reason or url_reason,
                sample=text_sample,
            )

        family, score, detected, reason = detect_family(
            url=url,
            anchor_text=anchor_text,
            rules=self.rules,
            min_score=self.thresholds.phase_a_min_score,
            margin=self.thresholds.phase_a_margin,
            min_independent_signals=self.thresholds.min_independent_signals,
        )
        signals.update(detected)
        # The raw score survives even when detection abstains, because the
        # acquisition floor is a different question from acceptance.
        best = score_families(url=url, anchor_text=anchor_text, rules=self.rules)
        best_score = best[0].score if best else 0.0
        # A single filename hint is worth acquiring text for: it lifts the
        # plausible-but-unconfident score above the acquire floor so Phase A
        # defers instead of abstaining. It never declares the family itself.
        if family is None and (reason or "family_undetected") == "family_undetected":
            if len(hints) == 1:
                signals["structure_hint"] = hints[0]
                best_score = max(best_score, self.rules.weights.structure)
            elif len(hints) > 1:
                signals["structure_hints_ambiguous"] = 1
        signals["best_score"] = best_score
        return family, "heuristic" if family else "none", score, signals, reason

    def _candidate_universe(self) -> list[EntityCandidate]:
        """Every institution entity, never a truncated prefix.

        ER's own blocking decides which candidates a mention can pair with, so
        the universe must be complete: the old fixed ``LIMIT 500`` silently
        dropped every institution past the 500th id and a verbatim letterhead
        could not resolve. The table is bounded by the institution inventory
        (1-2k rows in v1); the mention count is bounded by the planner.
        """
        if self.candidates_provider is not None:
            return list(self.candidates_provider())
        if self.entities is None or not hasattr(self.entities, "list"):
            return []
        rows = self.entities.list(kind="institution", limit=None, include_merged=False)
        if not rows:
            return []
        institution_ids = {int(row.id) for row in rows if getattr(row, "id", None) is not None}
        alias_index = self._alias_index(institution_ids)
        candidates: list[EntityCandidate] = []
        for row in rows:
            if getattr(row, "merged_into_entity_id", None) is not None:
                continue
            entity_id = getattr(row, "id", None)
            candidates.append(
                EntityCandidate(
                    entity_id=entity_id,
                    canonical_name=row.canonical_name,
                    state=getattr(row, "state", None),
                    city=getattr(row, "city", None),
                    aliases=alias_index.get(entity_id, []),
                )
            )
        return candidates

    def _alias_index(self, entity_ids: set[int] | None = None) -> dict[int, list[Alias]]:
        """Live aliases grouped by entity, in one read, for institutions only.

        The candidate universe is the whole institution table, so a per-entity
        query would be one round trip per candidate for every document. The
        alias table is small (thousands of rows) and this is the same
        non-rejected set ``list_for_entity`` exposes. ``entity_ids`` is the
        institution universe: an alias of a hospital (or any other kind) is
        never a name an institution mention may resolve through.
        """
        if self.aliases is None:
            return {}
        index: dict[int, list[Alias]] = {}
        for row in self.aliases.list_all():
            entity_id = int(row.entity_id)
            if entity_ids is not None and entity_id not in entity_ids:
                continue
            index.setdefault(entity_id, []).append(
                Alias(
                    alias=row.alias,
                    alias_type=row.alias_type,
                    confidence=row.confidence if row.confidence is not None else 1.0,
                    source_id=getattr(row, "source_id", None),
                )
            )
        return index

    def institution_entity(self, document: Any) -> int | None:
        """The entity the document's host uniquely belongs to, or ``None``.

        The inventory established ``domain -> entity``; a document served from
        that host is the same institution even when the crawl never stamped the
        reference onto it. ``None`` when the host is unknown or its best match
        is split between institutions - never a guess.
        :meth:`fmd.db.repositories.InstitutionDomainsRepo.entity_for_host`
        normalises the seed host (``www.``) and matches whole host labels.
        """
        if self.institution_domains is None:
            return None
        host = document_host(document)
        if not host:
            return None
        return self.institution_domains.entity_for_host(str(host))

    def _institution_name(self, entity_id: int | None) -> str | None:
        """The institution's canonical name for entity/domain evidence, or ``None``.

        Programme evidence already carries the entity's name in DB-backed runs;
        the entity repository is read when only it is wired. An unknown entity
        stays unknown - the URL never invents an institution name.
        """
        if entity_id is None:
            return None
        key = int(entity_id)
        if self.programme_evidence is not None:
            evidence = self.programme_evidence(key)
            if evidence is not None and evidence.institution_name:
                return evidence.institution_name
        if self.entities is not None:
            entity = self.entities.get(key)
            if entity is not None:
                return getattr(entity, "canonical_name", None)
        return None

    def entity_verdict(
        self, document: Any, *, text_sample: str | None, anchor_text: str | None = None
    ) -> tuple[int | None, str | None]:
        """Resolve just the entity from text that is already free to read.

        Phase B uses this before paying for a conversion: when the born-digital
        text is in hand and ER still cannot name one institution, more pages
        will not settle it. Returns ``(entity_id, reason)``: a link, or the
        planner's entity code (``entity_ambiguous`` / ``entity_unresolved`` /
        ``entity_undetected``).
        """
        entity_id, _score, _candidates, reason = self._resolve_entity(
            document,
            text_sample=text_sample,
            anchor_text=anchor_text,
            max_mentions=self.thresholds.max_headings,
        )
        return entity_id, reason

    def _resolve_entity(
        self,
        document: Any,
        *,
        text_sample: str | None,
        anchor_text: str | None,
        max_mentions: int | None = None,
    ) -> tuple[int | None, float, list[EntityCandidatePlan], str | None]:
        mentions = collect_mentions(
            document,
            text_sample=text_sample,
            anchor_text=anchor_text,
            lexicon=self.er_config.lexicon,
            max_mentions=max_mentions or self.max_mentions,
            normalise=lambda value: normalise(value),
        )
        if not mentions:
            return None, 0.0, [], "entity_undetected"
        candidates = self._candidate_universe()
        if not candidates:
            return None, 0.0, [], "entity_unresolved"

        source_id = getattr(document, "source_id", None)
        resolutions = resolve(
            [
                Mention(text=name, doc_id=_doc_id(document), source_id=source_id)
                for name in mentions
            ],
            candidates,
            config=self.er_config,
            router=self.router,
        )
        return _summarise(resolutions)


def _doc_id(document: Any) -> str | None:
    value = getattr(document, "id", None)
    return None if value is None else str(value)


def _summarise(
    resolutions: Sequence[Resolution],
) -> tuple[int | None, float, list[EntityCandidatePlan], str | None]:
    """Decide the link from ER output without ever overriding a manual decision."""
    seen: dict[tuple[int | None, str], EntityCandidatePlan] = {}
    accepted: dict[int, float] = {}
    manual: dict[int, float] = {}
    any_adjudicate = False

    for resolution in resolutions:
        for scored in resolution.candidates:
            candidate = scored.candidate
            key = (candidate.entity_id, candidate.canonical_name)
            plan = EntityCandidatePlan(
                entity_id=candidate.entity_id,
                canonical_name=candidate.canonical_name,
                score=scored.score,
                band=scored.band,
                decided_by=resolution.audit.decided_by,
            )
            if key not in seen or plan.score > seen[key].score:
                seen[key] = plan
            if scored.band == "adjudicate":
                any_adjudicate = True
            if scored.band == "accept" and candidate.entity_id is not None:
                accepted[candidate.entity_id] = max(
                    accepted.get(candidate.entity_id, 0.0), scored.score
                )
        chosen = resolution.chosen
        if chosen is not None and chosen.entity_id is not None:
            accepted[chosen.entity_id] = max(accepted.get(chosen.entity_id, 0.0), resolution.score)
            if resolution.audit.decided_by == "manual":
                manual[chosen.entity_id] = max(manual.get(chosen.entity_id, 0.0), resolution.score)

    candidates = sorted(
        seen.values(), key=lambda item: (-item.score, item.canonical_name, item.entity_id or 0)
    )

    # A human confirmation outranks any score (brief §10), even when a second
    # candidate also lands in the accept band.
    if len(manual) == 1:
        entity_id, score = next(iter(manual.items()))
        return entity_id, score, candidates, None
    if len(manual) > 1:
        return None, 0.0, candidates, "entity_ambiguous"
    if len(accepted) == 1:
        entity_id, score = next(iter(accepted.items()))
        return entity_id, score, candidates, None
    if len(accepted) > 1:
        # Two candidates above the auto-accept band: never pick between them.
        return None, 0.0, candidates, "entity_ambiguous"
    if any_adjudicate:
        # The 0.40–0.85 band needs a model or a human; without one it is review.
        return None, 0.0, candidates, "entity_ambiguous"
    return None, 0.0, candidates, "entity_unresolved"


def duplicate_alias_plan(
    plan: DocumentPlan, canonical: Any | None, canonical_id: int
) -> DocumentPlan:
    """The plan for a byte-identical alias: share the canonical, never extract.

    The alias carries the canonical's family/entity (so the two can never
    disagree) but is ``not_applicable`` with ``duplicate_of:<canonical id>``:
    extraction selects the canonical document only. The reason is the durable
    alias relation; the alias row and its snapshot stay untouched so
    provenance from the alias URL still resolves to the same bytes.
    """
    family = getattr(canonical, "extraction_family", None)
    entity_id = getattr(canonical, "entity_id", None)
    confidence = getattr(canonical, "plan_confidence", None)
    return plan.model_copy(
        update={
            "family": family,
            "family_source": "reference" if family else "none",
            "entity_id": entity_id,
            "entity_candidates": [],
            "confidence": float(confidence) if confidence is not None else 0.0,
            "abstain_reason": duplicate_reason(canonical_id),
            "defer_reason": None,
            "state": "not_applicable",
            "signals": {**plan.signals, "duplicate_of": canonical_id},
        }
    )


def duplicate_alias_for(
    documents: Any, document_id: int, plan: DocumentPlan
) -> DocumentPlan | None:
    """The alias plan when ``document_id`` duplicates an earlier evidence document.

    ``documents`` must expose ``duplicate_canonical(id)`` (the byte-identity
    lookup) and ideally ``get(id)``; a minimal fake without the lookup simply
    never dedupes. Returns ``None`` for unique documents, canonical documents
    and non-evidence roles.
    """
    if plan.role != ROLE_EVIDENCE:
        return None
    canonical_for = getattr(documents, "duplicate_canonical", None)
    if canonical_for is None:
        return None
    canonical_id = canonical_for(int(document_id))
    if canonical_id is None or int(canonical_id) == int(document_id):
        return None
    getter = getattr(documents, "get", None)
    canonical = getter(int(canonical_id)) if getter is not None else None
    return duplicate_alias_plan(plan, canonical, int(canonical_id))


def persist_plan(documents: Any, document: Any, plan: DocumentPlan) -> Any | None:
    """Write a plan onto ``documents``; returns the updated row when supported.

    This is the one write seam every planner uses (crawl, phase-B bridge,
    planning pass, semantic admission), so duplicate identity is enforced here:
    when the document's latest snapshot bytes already belong to an earlier
    evidence document, the plan is folded into an alias of that canonical
    document instead of planning the same page again.
    """
    setter = getattr(documents, "set_plan", None)
    if setter is None:
        return None
    document_id = getattr(document, "id", None)
    if document_id is None:
        return None
    alias = duplicate_alias_for(documents, int(document_id), plan)
    if alias is not None:
        plan = alias
    return setter(
        document_id,
        source_id=getattr(document, "source_id", None),
        extraction_family=plan.family,
        entity_id=plan.entity_id,
        plan_state=plan.persisted_state,
        plan_confidence=plan.confidence,
        plan_reason=plan.persisted_reason,
        role=plan.role,
        kind=plan.document_kind,
    )
