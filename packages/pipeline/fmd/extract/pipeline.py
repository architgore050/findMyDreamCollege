"""Snapshot -> text -> guided JSON -> validation -> claims (brief §9).

The pipeline is deliberately thin: it never parses document prose itself and it
never computes anything. Every number it publishes has already passed
:mod:`fmd.extract.validate`, and the model call is audited through the router.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from fmd.acquire.canonical import outline_to_sections
from fmd.acquire.outline import OutlineNode, SectionIndex, outline_summary
from fmd.acquire.parse_cache import acquire_document
from fmd.acquire.types import PageSpan
from fmd.concurrency import ordered_parallel_map
from fmd.config import Registry, get_registry
from fmd.config.models import ModelsConfig, ProviderConfig
from fmd.db.repositories import (
    ClaimCreate,
    ClaimsRepo,
    EntitiesRepo,
    ExtractionCreate,
    ExtractionRecord,
    ExtractionsRepo,
    SectionNodeCreate,
    SectionsRepo,
    SectionTreeWrite,
    SnapshotRecord,
    SnapshotsRepo,
)
from fmd.extract.chunking import (
    CONTEXT_EXCEEDED,
    ChunkedExtractError,
    ChunkingConfig,
    ChunkResume,
    ContextExceeded,
    TextWindow,
    chunk_failed_code,
    claim_dedupe_keys,
    claim_keys_record,
    classify_failure,
    dedupe_claims,
    dedupe_identical_claims,
    estimate_input_tokens,
    filter_known_claims,
    is_context_overflow,
    known_claim_keys,
    merge_ranges,
    plan_windows,
    split_window,
    table_spans,
    to_absolute_offsets,
    uncovered_ranges,
)
from fmd.extract.derive import derived_accreditation_claims
from fmd.extract.join import AisheJoin, apply_aishe_join, resolve_aishe_join
from fmd.extract.pdf import (
    ExtractedDoc,
    TierPolicy,
    TierUnavailable,
    VLMAdjudicator,
)
from fmd.extract.prompts import load_prompt, user_message
from fmd.extract.schemas import FamilyDocument, UnknownFamily, schema_for
from fmd.extract.tokens import TokenCounter
from fmd.extract.validate import (
    DERIVATION_VERSION,
    Bands,
    FieldOutcome,
    Rejection,
    SpanRewrite,
    quote_occurrence_count,
    validate_document,
)
from fmd.llm import ModelRouter
from fmd.plan.gates import AdmissionPolicy, AdmissionVerdict
from fmd.recognition import dedupe_recognition_claims
from fmd.store import SnapshotStore

logger = logging.getLogger(__name__)


class ExtractError(RuntimeError):
    """The snapshot cannot be extracted in this configuration."""


@dataclass(frozen=True)
class ExtractTarget:
    snapshot_id: int
    entity_id: int
    family: str
    #: Migration 0016: the planned document kind (naac_grade_sheet,
    #: ugc_recognition, ...). Metadata for the abstain decision only: it is
    #: never quoted and never becomes a claim.
    document_kind: str | None = None


@dataclass(frozen=True)
class ExtractFocus:
    """A targeted re-extraction request emitted by the gap-fill stage.

    It carries a question and a page/section hint, never a value. The prompt
    gets it as metadata (not quotable text), the normal schema/validation path
    runs unchanged, and the resulting claims carry verbatim spans from the
    document itself.
    """

    field: str
    question: str
    hint: str | None = None
    predicate: str | None = None
    gap_id: str | None = None
    #: Per-request records when several gap-fill requests for one snapshot are
    #: answered by a single focused call (:meth:`merge`). Excluded from
    #: equality/hash: the merged view is what the prompt and structure use.
    parts: tuple[dict[str, Any], ...] = field(default=(), compare=False, hash=False)

    def as_structure(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "gap_id": self.gap_id,
            "field": self.field,
            "predicate": self.predicate,
            "question": self.question,
            "hint": self.hint,
        }
        if self.parts:
            payload["parts"] = [dict(part) for part in self.parts]
        return payload

    def metadata(self) -> str:
        hint = f" Page/section hint: {self.hint}." if self.hint else ""
        return (
            f"Field to re-check: {self.field}. Question: {self.question}.{hint} "
            "Answer only with a verbatim quote from the document text; abstain "
            "with a reason when the document does not contain it."
        )

    @property
    def hints(self) -> tuple[str, ...]:
        """Every hint this focus carries (one per merged request)."""
        if self.parts:
            return tuple(str(part["hint"]) for part in self.parts if part.get("hint") is not None)
        return (self.hint,) if self.hint else ()

    @classmethod
    def merge(cls, focuses: Sequence[ExtractFocus]) -> ExtractFocus:
        """One focus asking every field of a snapshot's pending requests.

        One document call per snapshot is the point: N fields must not cost N
        whole-document re-reads. Each part keeps its own gap id and hint in
        :attr:`parts` (persisted in the extraction structure), while the
        rendered metadata names every field and question.
        """
        items = list(focuses)
        if not items:
            raise ValueError("cannot merge an empty focus list")
        if len(items) == 1:
            return items[0]
        return cls(
            field=", ".join(item.field for item in items),
            question=" ".join(f"[{item.field}] {item.question}" for item in items),
            hint="; ".join(item.hint for item in items if item.hint) or None,
            predicate=", ".join(item.predicate for item in items if item.predicate) or None,
            gap_id=",".join(item.gap_id for item in items if item.gap_id) or None,
            parts=tuple(item.as_structure() for item in items),
        )


#: Abstain reason codes that are a terminal answer about the document text.
#: Re-reading the same bytes with a narrower question cannot change them.
TERMINAL_ABSTAIN_REASONS = frozenset({"not_in_source", "not_requested"})


def focus_already_answered(structure: Mapping[str, Any] | None, focus: ExtractFocus) -> bool:
    """Can an existing extraction answer this focused re-ask without a call?

    True when every focused field already has a ``resolved`` outcome, or only
    terminal abstentions (``not_in_source`` / ``not_requested``): the text is
    the same bytes, so another read can only reproduce the same answer. An
    ``unresolved`` / ``ambiguous`` / reasonless abstain is not terminal - the
    model may resolve it with the narrower question, so it is retried.
    """
    outcomes = (structure or {}).get("outcomes")
    if not isinstance(outcomes, list):
        return False
    targets = (
        [(part.get("field"), part.get("predicate")) for part in focus.parts]
        if focus.parts
        else [(focus.field, focus.predicate)]
    )
    for field_name, predicate in targets:
        names = {name for name in (field_name, predicate) if name}
        matches = [
            item
            for item in outcomes
            if isinstance(item, Mapping)
            and (item.get("field") in names or item.get("predicate") in names)
        ]
        if not matches:
            return False
        if any(item.get("outcome") == "resolved" for item in matches):
            continue
        reasons = {((item.get("abstain") or {}).get("reason_code")) for item in matches}
        if not reasons <= TERMINAL_ABSTAIN_REASONS:
            return False
    return True


def resume_model_for(router: Any, policy: TierPolicy) -> str | None:
    """The one model every extracting tier resolves to, or ``None``.

    The extraction resume key is ``(tool_version, prompt_version, model,
    schema_version, derivation_version)``; the model is only knowable before
    the parse when it does not depend on the acquisition tier. T3 is excluded
    (human queue, never a model call).
    """
    profiles = getattr(getattr(router, "models", None), "profiles", None) or {}
    purposes = {policy.profile_for(tier) for tier in ("T0", "T1", "T2", "T2b")}
    models = {getattr(profiles.get(purpose), "model", None) for purpose in purposes}
    models.discard(None)
    return models.pop() if len(models) == 1 else None


def _record_schema_version(record: Any) -> str | None:
    """The schema digest a stored row carries: column first, structure mirror next."""
    value = getattr(record, "schema_version", None)
    if value is not None:
        return str(value)
    structure = getattr(record, "structure", None)
    if isinstance(structure, Mapping):
        mirrored = structure.get("schema_version")
        return str(mirrored) if mirrored is not None else None
    return None


def _record_derivation_version(record: Any) -> str | None:
    """The derivation stamp a stored row carries (``None`` on legacy rows)."""
    structure = getattr(record, "structure", None)
    if isinstance(structure, Mapping):
        value = structure.get("derivation_version")
        return str(value) if value is not None else None
    return None


def _schema_version_for_prompt(prompt_ref: str) -> str | None:
    """Current schema digest for the family a prompt ref names, or ``None``.

    A prompt ref is ``<family>@<version>``; an unparseable ref keeps the
    schema term out of the comparison rather than guessing a family.
    """
    family = prompt_ref.split("@", 1)[0]
    try:
        return schema_for(family).schema_version()
    except UnknownFamily:
        return None


def extraction_matches_resume_key(
    record: Any,
    *,
    tool_version: str,
    prompt_ref: str,
    model: str | None,
    schema_version: str | None,
) -> bool:
    """Does ``record`` match the full resume key?

    ``(tool_version, prompt_version, model, schema_version,
    derivation_version)``. ``model``/``schema_version`` compare only when
    known (``None``); derivation always compares, so a legacy row with no
    stamp is stale exactly once and a row stamped by older derivation code
    never satisfies a newer derivation.
    """
    if getattr(record, "tool_version", None) != tool_version:
        return False
    if getattr(record, "prompt_version", None) != prompt_ref:
        return False
    if model is not None and getattr(record, "model", None) != model:
        return False
    if schema_version is not None and _record_schema_version(record) != schema_version:
        return False
    return _record_derivation_version(record) == DERIVATION_VERSION


def target_for_document(document: Any, snapshot_id: int) -> tuple[ExtractTarget | None, str | None]:
    """Build a target from a document's plan columns (``documents.*``, 0003).

    This is the only seam that knows how a document becomes an extraction
    target. Returns ``(target, None)`` or ``(None, reason_code)``; a reason code
    is a stable string (``missing_family``, ``unresolved_entity``,
    ``needs_review``, ``unsupported_family:<name>``) so abstentions are countable.
    """
    if getattr(document, "plan_state", None) == "needs_review":
        # A parked document is the human queue, never extraction work. The
        # extract queue already excludes it; enforcing the same refusal here
        # covers callers that hand over a snapshot directly (a batched batch
        # selected before the acquire half parked it, or a gap-fill request).
        return None, "needs_review"
    family = getattr(document, "extraction_family", None)
    if not family:
        return None, "missing_family"
    entity_id = getattr(document, "entity_id", None)
    if entity_id is None:
        return None, "unresolved_entity"
    try:
        schema_for(str(family))
    except UnknownFamily:
        return None, f"unsupported_family:{family}"
    return (
        ExtractTarget(
            snapshot_id=snapshot_id,
            entity_id=int(entity_id),
            family=str(family),
            document_kind=getattr(document, "kind", None),
        ),
        None,
    )


@dataclass
class ExtractResult:
    target: ExtractTarget
    extraction_id: int | None = None
    doc: ExtractedDoc | None = None
    claims: list[Any] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)
    rewrites: list[SpanRewrite] = field(default_factory=list)
    outcomes: list[FieldOutcome] = field(default_factory=list)
    adjudications: list[dict[str, Any]] = field(default_factory=list)
    skipped: bool = False
    needs_review: bool = False
    review: dict[str, Any] | None = None
    #: Chunk-path summary (``None`` on the single-pass path, which is unchanged).
    #: Shape documented in ``fmd/extract/chunking.py`` and runbook §9.
    chunking: dict[str, Any] | None = None
    #: Ids of older active claims this extraction retired (same snapshot,
    #: entity and predicate) via ``superseded_by`` (invariant 8).
    superseded: list[int] = field(default_factory=list)
    #: How many of those retirements had no same-predicate successor
    #: (retired in place, ``retired_at`` set, ``superseded_by`` NULL;
    #: derivation v10). Surfaced as the ``superseded_without_successor``
    #: stage counter.
    superseded_without_successor: int = 0
    #: Parse provenance (W10 parse cache): ``mode`` (``cache``|``live``|
    #: ``cache_only``), ``cache_hit``, ``pages``, and for misses the stable
    #: ``reason`` (``no_cache_entry``, ``missing_parse_cache``, ...) plus
    #: ``stored`` when the fresh parse was written to the cache.
    acquire: dict[str, Any] | None = None
    #: Post-acquisition admission refusal (``not_mlt_relevant`` /
    #: ``no_mlt_programme``): no model call, no extraction row. The orchestrator
    #: persists it on the document so the queue stops re-acquiring it.
    refused: str | None = None
    #: The refusing gate's signals (relevance hits, subject hits, first offset,
    #: programme evidence): the run-summary record keeps them for analysis.
    refusal: dict[str, Any] | None = None
    #: A focused re-ask settled against an existing extraction row instead of
    #: appending another copy of the same document (gap-fill reuse).
    reused: bool = False
    #: Duplicate targets merged by snapshot in the enclosing :meth:`run_batch`.
    batch_deduped: int = 0


class ExtractPipeline:
    def __init__(
        self,
        router: ModelRouter,
        *,
        snapshots: SnapshotsRepo,
        extractions: ExtractionsRepo,
        claims: ClaimsRepo,
        store: SnapshotStore,
        tool: str = "fmd.extract",
        tool_version: str = "1.0.0",
        policy: TierPolicy | None = None,
        bands: Bands | None = None,
        observed_at: datetime | None = None,
        default_confidence: float = 0.5,
        adjudicate: bool = False,
        adjudicator: VLMAdjudicator | None = None,
        sections: SectionsRepo | Any | None = None,
        entities: Any | None = None,
        parse_cache: Any | None = None,
        t2_parse_cache: Any | None = None,
        t0_parse_cache: Any | None = None,
        t0: Any = None,
        t1: Any = None,
        t2: Any = None,
        t2b: Any = None,
        allow_convert: bool = True,
        window_concurrency: int = 1,
        predicates: Any | None = None,
        admission: AdmissionPolicy | None = None,
        human_reviewed: Callable[[int], bool] | None = None,
    ) -> None:
        self.router = router
        self.snapshots = snapshots
        self.extractions = extractions
        self.claims = claims
        self.store = store
        #: The predicate registry (``config/predicates.yaml``), when wired: it
        #: lets validation re-attribute a quote the registry marks as another
        #: predicate's scope instead of rejecting the fact downstream.
        self.predicates = predicates
        #: Parse cache (W10). ``None`` keeps the legacy fused behaviour: every
        #: run converts inline and nothing is cached.
        self.parse_cache = parse_cache
        #: T2 parse cache (wave v1-w3): consumed after the T1 lookup so a
        #: stored OCR parse skips the OCR run; live T2 results store here.
        self.t2_parse_cache = t2_parse_cache
        #: T0 parse cache: the deterministic pdftext text-layer parse. Consumed
        #: last (a final T0 parse), and stores what the probe already read so a
        #: cycle never reads the same bytes twice.
        self.t0_parse_cache = t0_parse_cache
        #: Injected tier callables (test seams, passed straight through to the
        #: tier dispatcher).
        self.t0 = t0
        self.t1 = t1
        self.t2 = t2
        self.t2b = t2b
        #: ``False`` for ``extract --from-cache`` / ``--no-acquire``: a missing
        #: cached parse is reported (``missing_parse_cache``), never converted.
        self.allow_convert = allow_convert
        #: Bounded chunk-window prefetch (models.yaml ``extract``); 1 keeps the
        #: serial window loop unchanged.
        self.window_concurrency = max(1, int(window_concurrency))
        #: The section-tree repo (W8). ``None`` keeps the outline audit-only:
        #: it still rides in ``structure_json`` but is not persisted as rows.
        self.sections = sections
        #: Post-acquisition admission gates (relevance + programme), applied to
        #: every acquired text before any model call. ``None`` keeps the
        #: pipeline inert (pure unit tests); the orchestrator always supplies
        #: the registry-driven policy.
        self.admission = admission
        #: Human decisions outrank automatic gates: a document a person linked
        #: is never re-refused behind their back.
        self.human_reviewed = human_reviewed
        #: Entity repository for the exact AISHE join (migration 0016). It is
        #: only consulted when a document prints an AISHE code; a code without
        #: a wired repository fails loudly instead of skipping the join.
        self.entities = entities
        self.tool = tool
        self.tool_version = tool_version
        self.policy = policy or TierPolicy.load()
        self.bands = bands or Bands.load()
        self.observed_at = observed_at
        self.default_confidence = default_confidence
        self.adjudicator = adjudicator
        if adjudicate and adjudicator is None:
            self.adjudicator = VLMAdjudicator(router)
        #: Resolved token counter, cached across documents (loading the served
        #: GGUF vocabulary is a once-per-process cost, not a per-document one).
        self._token_counter: TokenCounter | None = None
        self._token_counter_key: tuple[Any, ...] | None = None
        #: Duplicate targets the last :meth:`run_batch` merged by snapshot. A
        #: snapshot has one in-flight extraction per batch; the counter keeps
        #: the merge visible instead of silently dropping queue entries.
        self.last_batch_deduped = 0

    # ------------------------------------------------------------------ public API

    def run(
        self,
        target: ExtractTarget,
        focus: ExtractFocus | None = None,
        *,
        reuse_extraction: bool = False,
    ) -> ExtractResult:
        snapshot = self.snapshots.get(target.snapshot_id)
        if snapshot is None:
            raise ExtractError(f"snapshot {target.snapshot_id} does not exist")
        prompt = load_prompt(target.family)
        # A gap-fill re-ask is a repeat of an extraction we already hold: it
        # must not append another copy of the same document. With
        # ``reuse_extraction`` the latest matching row is reused (no new
        # ``extractions`` row), and a field the row already answered terminally
        # is settled without a model call at all.
        reused = (
            self._reusable_extraction(snapshot.id, prompt.ref)
            if focus is not None and reuse_extraction
            else None
        )
        if reused is not None and focus_already_answered(reused.structure, focus):
            logger.info(
                "snapshot %s: focused re-ask already answered by extraction %s; reusing it",
                snapshot.id,
                reused.id,
            )
            return ExtractResult(
                target=target,
                extraction_id=reused.id,
                skipped=True,
                reused=True,
            )
        # A focused re-extraction bypasses the "already extracted" skip - the
        # whole point is a narrower second look - but when it reuses a row it
        # resumes from that row's windows so completed work is never re-called.
        already = False if focus is not None else self._already_extracted(snapshot.id, prompt.ref)
        resume = (
            self._chunk_resume(snapshot.id, prompt.ref) if already or reused is not None else None
        )
        if already and (resume is None or not resume.has_failures):
            logger.info(
                "skipping snapshot %s (%s): already extracted at tool_version %s",
                snapshot.id,
                prompt.ref,
                self.tool_version,
            )
            return ExtractResult(target=target, skipped=True)

        data = self.store.get(snapshot.sha256)
        doc, provenance = acquire_document(
            data,
            content_type=snapshot.content_type,
            policy=self.policy,
            cache=self.parse_cache,
            t2_cache=self.t2_parse_cache,
            t0_cache=self.t0_parse_cache,
            snapshot_sha256=snapshot.sha256,
            t0=self.t0,
            t1=self.t1,
            t2=self.t2,
            t2b=self.t2b,
            allow_convert=self.allow_convert,
        )
        acquire_info = _acquire_info(provenance)
        if doc is None:
            # Cache-only mode with no cached parse (extract --from-cache /
            # --no-acquire): record the stable reason and continue with the
            # next document — Docling is never invoked on this path.
            logger.info(
                "snapshot %s has no cached parse (mode=%s); recorded %s",
                snapshot.id,
                acquire_info.get("mode"),
                acquire_info.get("reason"),
            )
            return ExtractResult(target=target, skipped=True, acquire=acquire_info)
        if doc.is_empty:
            engine = doc.engine_meta or {}
            raise TierUnavailable(
                f"snapshot {snapshot.id}: every available tier produced empty text "
                f"(tier={doc.tier} tool={doc.tool} pages={len(doc.pages or doc.page_map)} "
                f"engine={engine.get('engine') or 'n/a'} "
                f"notes={'; '.join(doc.notes) or 'none'})"
            )
        if doc.ocr_anomaly or doc.needs_review:
            # A decoder loop or a failed script self-check is not evidence. Route
            # to the human queue and emit no claims from this document.
            reasons = ", ".join(doc.anomaly_reasons) or "tier_escalation"
            logger.warning("snapshot %s routed to T3 (%s); no claims emitted", snapshot.id, reasons)
            return ExtractResult(
                target=target,
                doc=doc,
                skipped=True,
                needs_review=True,
                review=doc.as_review_item(),
                acquire=acquire_info,
            )

        admission = self._admission_verdict(snapshot, target, doc)
        if admission is not None and not admission.admitted:
            # The text that was actually acquired names no MLT programme (or
            # the institution demonstrably runs none): refuse before the model
            # call and before any extraction row. The orchestrator records the
            # reason on the document so the queue stops re-acquiring it.
            logger.info(
                "snapshot %s refused by admission gate: %s",
                snapshot.id,
                admission.reason,
            )
            return ExtractResult(
                target=target,
                doc=doc,
                skipped=True,
                refused=admission.reason,
                refusal=admission.signals,
                acquire=acquire_info,
            )

        schema = schema_for(target.family)
        purpose = self.policy.profile_for(doc.tier)
        model = self._model_for(purpose)
        observed_at = self.observed_at or snapshot.fetched_at
        config = ChunkingConfig.from_models(
            self.router.models,
            (getattr(self.router.models, "profiles", None) or {}).get(purpose),
        )
        counter = self._resolve_token_counter(config)
        # The prompt (system text + user-turn envelope + outline metadata) is
        # charged against the served context too. When the served tokenizer is
        # loaded it is measured instead of trusted to the static headroom: the
        # placement prompt alone is ~2.7k tokens, more than the 2048 default.
        prompt_overhead = _prompt_overhead_tokens(
            prompt.text,
            counter,
            document_sections=_document_sections_metadata(doc),
            focus=focus.metadata() if focus is not None else None,
        )
        if prompt_overhead is not None:
            config = replace(
                config,
                prompt_headroom_tokens=max(config.prompt_headroom_tokens, prompt_overhead),
            )
        if not config.fits(doc.text, counter):
            # W4: the canonical text cannot fit one call. Chunk it when enabled;
            # otherwise fail with the honest sizing code before wasting a call.
            if not config.enabled:
                estimated = estimate_input_tokens(
                    prompt.text, user_message(doc.text), chars_per_token=config.chars_per_token
                )
                measured = (
                    f", {counter.count(doc.text)} measured document tokens"
                    if counter.source == "measured"
                    else ""
                )
                raise ContextExceeded(
                    f"snapshot {snapshot.id}: canonical text is {len(doc.text)} chars "
                    f"(~{estimated} tokens with the system prompt{measured}), over the "
                    f"context budget of {config.context_tokens} tokens "
                    f"({config.output_tokens} reserved for output, "
                    f"{config.prompt_headroom_tokens} prompt headroom); enable "
                    "chunking in config/models.yaml:chunking"
                )
            return self._run_chunked(
                target,
                snapshot,
                doc,
                prompt,
                schema,
                purpose,
                model,
                observed_at,
                config,
                resume,
                acquire_info=acquire_info,
                token_counter=counter,
                prompt_overhead=prompt_overhead,
                focus=focus,
                reused=reused,
            )

        try:
            section_bounds, section_source = _doc_section_bounds(doc)
            payload = self.router.call(
                purpose,
                schema,
                prompt.text,
                user_message(
                    doc.text,
                    document_sections=_document_sections_metadata(doc),
                    document_kind=target.document_kind,
                    focus=focus.metadata() if focus is not None else None,
                ),
                input_ref=f"{snapshot.sha256}:{target.family}:{prompt.version}",
            )
        except ContextExceeded:
            raise
        except Exception as exc:
            # The provider answered 400 "request (N tokens) exceeds the available
            # context size" — a sizing fault the estimate under-counted (config
            # budget above the served ceiling). Record it as context_exceeded,
            # never http_error; an operator must fix the budget, not retry.
            if is_context_overflow(str(exc)):
                raise ContextExceeded(
                    f"snapshot {snapshot.id}: provider reported the input did not fit the "
                    f"served context ({exc})"
                ) from exc
            raise
        if not isinstance(payload, FamilyDocument):
            raise ExtractError(
                f"router returned {type(payload).__name__}, expected a "
                f"{schema.__name__} family document"
            )

        validation = validate_document(
            payload,
            doc.text,
            extraction_id=0,
            entity_id=target.entity_id,
            bands=self.bands,
            observed_at=observed_at,
            default_confidence=self.default_confidence,
            tables=doc.tables,
            pages=doc.page_map or None,
            sections=section_bounds,
            section_source=section_source,
            predicate_rules=self.predicates,
        )
        # Exact AISHE join before adjudication: a NAAC results record prints the
        # institution's AISHE code, and only that code may re-attribute the claims
        # to the entity it accredits (never a name similarity).
        aishe_join = self._resolve_aishe_join(validation.claims, snapshot=snapshot)
        claims = apply_aishe_join(validation.claims, aishe_join)
        # Identical (entity, predicate, value) twins with no row context
        # collapse to one claim before persistence (2753/2758 shape: one
        # fact, opposite verdicts). Counted on the extraction structure.
        claims, identical_deduped = dedupe_identical_claims(claims)
        known = self._known_claim_keys(reused.id) if reused is not None else None
        if known is not None:
            # A reused row already holds the claims of the previous pass: the
            # focused call re-quotes them, so drop what is stored before
            # adjudication (never write a second copy of one fact).
            claims, _dropped_known = filter_known_claims(
                claims, known, similarity=config.dedupe_similarity
            )
        adjudications = self._adjudicate(claims, doc.text)

        if reused is not None:
            extraction = reused
        else:
            extraction = self.extractions.create(
                ExtractionCreate(
                    snapshot_id=snapshot.id,
                    tool=self.tool,
                    tool_version=self.tool_version,
                    model=model,
                    prompt_version=prompt.ref,
                    schema_name=schema.FAMILY,
                    schema_version=schema.schema_version(),
                    page_range=_page_range(doc),
                    text=doc.text,
                    structure={
                        **doc.to_structure(),
                        "family": target.family,
                        "schema_name": schema.FAMILY,
                        "schema_version": schema.schema_version(),
                        "derivation_version": DERIVATION_VERSION,
                        "prompt_sha256": prompt.sha256,
                        "rejections": [item.as_dict() for item in validation.rejections],
                        "rewrites": [item.as_dict() for item in validation.rewrites],
                        "outcomes": [item.as_dict() for item in validation.outcomes],
                        "outcome_counts": validation.outcome_counts(),
                        "flags": validation.flags(),
                        "flags_by_reason": validation.flags_by_reason(),
                        "adjudications": adjudications,
                        "aishe_join": aishe_join.as_structure(),
                        "identical_claims_deduped": identical_deduped,
                        "sections": _outline_structure(doc),
                        **({"focus": focus.as_structure()} if focus is not None else {}),
                    },
                )
            )
        self._persist_sections(snapshot, doc)

        to_store = [*claims, *derived_accreditation_claims(claims, text=doc.text)]
        if known is not None:
            to_store, _derived_dropped = filter_known_claims(
                to_store, known, similarity=config.dedupe_similarity
            )
        stored: list[Any] = []
        for claim in to_store:
            adjusted = _apply_adjudications(claim, adjudications)
            adjusted = _attach_bbox_provenance(adjusted, doc)
            stored.append(
                self.claims.create(adjusted.model_copy(update={"extraction_id": extraction.id}))
            )
        superseded, superseded_without_successor = self._supersede_previous(
            snapshot.id, extraction.id, validation.outcomes
        )

        return ExtractResult(
            target=target,
            extraction_id=extraction.id,
            doc=doc,
            claims=stored,
            rejections=validation.rejections,
            rewrites=validation.rewrites,
            outcomes=validation.outcomes,
            adjudications=adjudications,
            acquire=acquire_info,
            superseded=superseded,
            superseded_without_successor=superseded_without_successor,
            reused=reused is not None,
        )

    def run_batch(self, targets: list[ExtractTarget]) -> list[ExtractResult]:
        """Deterministic, resumable batch: one in-flight extraction per snapshot.

        Targets are sorted by ``(snapshot_id, family)`` and then deduped by
        snapshot: a snapshot queued twice (a partial resume plus a gap-fill
        re-ask, a stale queue row) is extracted once, and the merged count is
        kept on :attr:`last_batch_deduped` (and on the first result) instead of
        silently dropping queue entries.
        """
        ordered = sorted(targets, key=lambda item: (item.snapshot_id, item.family))
        unique: list[ExtractTarget] = []
        seen: set[int] = set()
        for target in ordered:
            if target.snapshot_id in seen:
                continue
            seen.add(target.snapshot_id)
            unique.append(target)
        self.last_batch_deduped = len(ordered) - len(unique)
        if self.last_batch_deduped:
            logger.info(
                "extract batch: merged %s duplicate target(s) by snapshot",
                self.last_batch_deduped,
            )
        results = [self.run(target) for target in unique]
        if results:
            results[0].batch_deduped = self.last_batch_deduped
        return results

    def _admission_verdict(
        self, snapshot: SnapshotRecord, target: ExtractTarget, doc: ExtractedDoc
    ) -> AdmissionVerdict | None:
        """Relevance + programme gates on the acquired text, before any model call.

        Every extraction route (queue, batched page-batch, gap-fill focus) goes
        through :meth:`run`, so this is the one seam that sees the acquired text
        for *every* document regardless of how its plan was produced: a Phase A
        ``linked`` row never re-checked its URL-only decision against the text,
        and an irrelevant prospectus was converted, extracted and mined for
        programme rows nobody asked for.

        A human decision outranks the automatic gates: a document a person
        linked is never re-refused behind their back.
        """
        if self.admission is None:
            return None
        document_id = int(getattr(snapshot, "document_id", 0) or 0)
        if self.human_reviewed is not None and self.human_reviewed(document_id):
            logger.info(
                "snapshot %s: admission gate bypassed, document %s was human-reviewed",
                snapshot.id,
                document_id,
            )
            return None
        return self.admission.verdict(doc.text, entity_id=target.entity_id, family=target.family)

    # ------------------------------------------------------------------ chunked path

    def _run_chunked(
        self,
        target: ExtractTarget,
        snapshot: SnapshotRecord,
        doc: ExtractedDoc,
        prompt: Any,
        schema: type,
        purpose: str,
        model: str | None,
        observed_at: datetime | None,
        config: ChunkingConfig,
        resume: ChunkResume | None,
        *,
        acquire_info: dict[str, Any] | None = None,
        token_counter: TokenCounter | None = None,
        prompt_overhead: int | None = None,
        focus: ExtractFocus | None = None,
        reused: ExtractionRecord | None = None,
    ) -> ExtractResult:
        """The W4 chunk loop: one call per window, one extraction row per run.

        Each window is a verbatim slice of the canonical text; validation
        resolves the model's quotes against the window exactly as in the
        single-pass path, then :func:`to_absolute_offsets` shifts every span to
        the window's absolute start, so stored ``char_start``/``char_end`` are
        global and bbox/page projection works unchanged.

        Sizing is token-accurate: the plan measures every window against
        ``usable_tokens`` (served context minus output and prompt reserve) with
        the served tokenizer when it is configured, else a conservative ratio,
        and records ``token_source``. The prompt reserve is the measured
        system-prompt + user-envelope cost when the served tokenizer is loaded
        (never below the configured headroom), so the whole rendered call fits,
        not just the body. No window is emitted over the budget, and each call
        is re-checked against the served context before it is sent.

        Failure isolation: a window that raises is recorded with
        ``chunk_failed:<n>`` (plus the classified provider reason). A
        ``context_exceeded`` window is split in half at a paragraph boundary and
        retried, at most ``max_window_splits`` times per lineage, every split
        recorded; an unrecovered failure stays visible. The remaining windows
        still run. Partial success is a real extraction row: claims from the
        windows that resolved are persisted with per-window outcomes, and a
        rerun retries only the failed windows.

        Coverage is honest: ``pages_covered`` counts pages fully inside the
        ranges successful windows owned, ``uncovered_ranges``/``pages_uncovered``
        list what was not read, and ``truncated`` is true whenever anything is
        uncovered (a failed window is never reported as full coverage).

        The window cap bounds one run's cost. When the cap stops the plan with
        text uncovered, the extraction records ``chunk_budget_exhausted`` with
        pages covered vs total; covering the tail needs a higher
        ``max_windows_per_document`` (and a rerun, which will skip the windows
        already done). When every window attempted in this pass fails, nothing
        is persisted and :class:`ChunkedExtractError` is raised so the run
        ledger records an abstention, not an empty success.
        """
        outline_index = SectionIndex(doc.canonical.outline) if doc.canonical is not None else None
        if config.usable_tokens <= 1:
            raise ContextExceeded(
                f"snapshot {snapshot.id}: no window budget left "
                f"({config.context_tokens} served context - {config.output_tokens} output - "
                f"{config.prompt_headroom_tokens} prompt); lower the reserves or raise the "
                "served context"
            )
        window_chars = config.window_chars_for(doc.text, token_counter)
        plan = plan_windows(
            doc.text,
            window_chars=window_chars,
            overlap_chars=config.overlap_chars_for(window_chars),
            max_windows=config.max_windows_per_document,
            min_window_chars=config.min_window_chars,
            page_map=doc.page_map,
            section_starts=_outline_starts(doc),
            strategy=config.window_strategy,
            max_window_chars=config.max_window_chars,
            protected_spans=table_spans(doc.text, doc.tables, doc.page_map),
            token_budget=config.usable_tokens if token_counter is not None else None,
            token_counter=token_counter,
        )
        logger.info(
            "snapshot %s: chunking %s chars into %s window(s) (~%s chars each, "
            "overlap %s, strategy %s, token budget %s from %s, max window %s tokens)",
            snapshot.id,
            plan.total_chars,
            plan.window_count,
            plan.window_chars,
            plan.overlap_chars,
            plan.strategy,
            plan.token_budget,
            plan.token_source,
            plan.max_window_tokens,
        )
        # A focused re-ask that reuses an existing row is limited to the windows
        # its hint names (window/page/section): the point is a narrower read,
        # not another whole-document pass. The full plan stays the reference
        # for the prior row's coverage, which is reused unchanged below.
        prior_chunking = (reused.structure or {}).get("chunking") if reused is not None else None
        prior_chunking = prior_chunking if isinstance(prior_chunking, Mapping) else {}
        windows = plan.windows
        if focus is not None and reused is not None:
            narrowed = _windows_for_focus(windows, focus, prior_chunking.get("windows") or ())
            if narrowed and len(narrowed) < len(windows):
                logger.info(
                    "snapshot %s: focused re-ask limited to %s of %s window(s) by hint %s",
                    snapshot.id,
                    len(narrowed),
                    len(windows),
                    ", ".join(focus.hints) or "none",
                )
                windows = narrowed
        rejections: list[Rejection] = []
        rewrites: list[SpanRewrite] = []
        outcomes: list[FieldOutcome] = []
        structure_rejections: list[dict[str, Any]] = []
        structure_rewrites: list[dict[str, Any]] = []
        structure_outcomes: list[dict[str, Any]] = []
        structure_flags: list[dict[str, Any]] = []
        adjudications: list[dict[str, Any]] = []
        window_rows: list[dict[str, Any]] = []
        splits: list[dict[str, Any]] = []
        collected: list[ClaimCreate] = []

        def base_row(window: TextWindow) -> dict[str, Any]:
            return {
                "index": window.index,
                "char_start": window.char_start,
                "char_end": window.char_end,
                "core_start": window.core_start,
                "core_end": window.core_end,
                "pages": list(window.pages),
                "core_pages": list(window.core_pages),
                "chars": window.length,
                "tokens": window.tokens,
            }

        def call_window(window: TextWindow) -> tuple[Any, int | None]:
            """Render, budget-check and call one window (runs on a worker thread).

            The whole rendered prompt (system prompt + delimited body + section
            metadata) is measured when the served tokenizer is loaded:
            ``prompt_tokens + output_tokens`` must fit the served context, not
            just the body. A window that fails that check raises
            :class:`ContextExceeded` without a call, so the bounded split
            recovery below treats it exactly like a provider overflow.
            """
            body = user_message(
                window.text,
                document_sections=_window_sections_metadata(outline_index, window),
                document_kind=target.document_kind,
                focus=focus.metadata() if focus is not None else None,
            )
            prompt_tokens: int | None = None
            if token_counter is not None and token_counter.source == "measured":
                prompt_tokens = token_counter.count(prompt.text) + token_counter.count(body)
            if (
                prompt_tokens is not None
                and prompt_tokens + config.output_tokens > config.context_tokens
            ):
                exc = ContextExceeded(
                    f"window {window.index}: prompt is {prompt_tokens} tokens plus "
                    f"{config.output_tokens} reserved output, over the "
                    f"{config.context_tokens}-token served context"
                )
                exc.prompt_tokens = prompt_tokens  # type: ignore[attr-defined]
                raise exc
            payload = self.router.call(
                purpose,
                schema,
                prompt.text,
                body,
                input_ref=f"{snapshot.sha256}:{target.family}:{prompt.version}:w{window.index}",
            )
            return payload, prompt_tokens

        # Bounded recovery queue: (window, split depth, parent index). A window
        # that overflows the served context is halved and its children retried,
        # at most max_window_splits deep; nothing loops forever because depth
        # strictly increases and every split shrinks the body.
        #
        # Calls are prefetched one bounded round at a time (at most
        # ``window_concurrency`` in flight) and consumed in queue order: the
        # generation runs in parallel while validation, offsets and claim
        # collection stay deterministic on this thread whatever completes
        # first. Resumed windows are not calls (their rows replay from the
        # prior run).
        queue: list[tuple[TextWindow, int, int | None]] = [(w, 0, None) for w in windows]
        next_index = windows[-1].index if windows else 0
        while queue:
            batch: list[tuple[TextWindow, int, int | None]] = []
            to_call: list[TextWindow] = []
            while queue and len(to_call) < self.window_concurrency:
                item = queue.pop(0)
                batch.append(item)
                if resume is None or resume.completed_row(item[0]) is None:
                    to_call.append(item[0])
            calls = ordered_parallel_map(call_window, to_call, max_workers=self.window_concurrency)
            for window, depth, parent in batch:
                prior = resume.completed_row(window) if resume is not None else None
                if prior is not None:
                    row = base_row(window)
                    row.update(
                        status="completed_prior_run",
                        code=None,
                        reason=None,
                        claims=prior.get("claims", 0),
                        claims_key=prior.get("claims_key", []),
                        prior_extraction_id=resume.prior_extraction_id if resume else None,
                        split_depth=depth,
                    )
                    if parent is not None:
                        row["parent"] = parent
                    window_rows.append(row)
                    continue
                row = base_row(window)
                _window, call_result, call_error = next(calls)
                window_claims: list[ClaimCreate] = []
                reason: str | None = None
                if call_error is not None:
                    exc = call_error
                    if isinstance(exc, ContextExceeded):
                        prompt_tokens = getattr(exc, "prompt_tokens", None)
                        if prompt_tokens is not None:
                            row["prompt_tokens"] = prompt_tokens
                    reason = classify_failure(exc)
                    logger.warning(
                        "window %s of snapshot %s failed (%s): %s",
                        window.index,
                        snapshot.id,
                        reason,
                        exc,
                    )
                    row.update(
                        status="failed",
                        code=chunk_failed_code(window.index),
                        reason=reason,
                        detail=str(exc)[:500],
                        claims=0,
                        claims_key=[],
                    )
                else:
                    assert call_result is not None
                    payload, prompt_tokens = call_result
                    if prompt_tokens is not None:
                        row["prompt_tokens"] = prompt_tokens
                    window_pages, window_sections = _window_scope_bounds(doc, window)
                    validation = validate_document(
                        payload,
                        window.text,
                        extraction_id=0,
                        entity_id=target.entity_id,
                        bands=self.bands,
                        observed_at=observed_at,
                        default_confidence=self.default_confidence,
                        tables=doc.tables,
                        pages=window_pages,
                        sections=window_sections,
                        section_source=_section_source(doc),
                        predicate_rules=self.predicates,
                        # The originating window knew its pages/sections: they
                        # are the first disambiguation scope for a generic
                        # quote, ahead of any full-text search.
                        window_pages=window_pages,
                        window_sections=window_sections,
                    )
                    window_adjudications = self._adjudicate(validation.claims, window.text)
                    adjudications.extend(
                        {**item, "window": window.index} for item in window_adjudications
                    )
                    for claim in validation.claims:
                        adjusted = _apply_adjudications(claim, window_adjudications)
                        window_claims.append(to_absolute_offsets(adjusted, window.char_start))
                    # Honest labels: validation ran against this window slice
                    # only, so a quote absent from the window reads
                    # ``unresolved_span`` there. When the same quote occurs
                    # several times in the full text, which occurrence the
                    # model meant cannot be known — that is ambiguous, and
                    # the record says so instead of blaming the quote.
                    window_ambiguous: dict[str, int] = {}
                    for item in validation.rejections:
                        if item.reason == "unresolved_span" and item.quote:
                            count = quote_occurrence_count(doc.text, item.quote)
                            if count > 1:
                                window_ambiguous[item.field] = count
                    for item in validation.rejections:
                        if item.field in window_ambiguous:
                            item = replace(
                                item,
                                reason="ambiguous_span",
                                detail=(
                                    f"{item.detail}; quote absent from originating "
                                    f"window {window.index} but occurs "
                                    f"{window_ambiguous[item.field]} times in full text"
                                ),
                            )
                        rejections.append(item)
                        structure_rejections.append({**item.as_dict(), "window": window.index})
                    for item in validation.rewrites:
                        shifted = replace(
                            item,
                            after_start=item.after_start + window.char_start,
                            after_end=item.after_end + window.char_start,
                        )
                        rewrites.append(shifted)
                        structure_rewrites.append({**shifted.as_dict(), "window": window.index})
                    for item in validation.outcomes:
                        absolute = replace(
                            item,
                            char_start=(
                                item.char_start + window.char_start
                                if item.char_start is not None
                                else None
                            ),
                            char_end=(
                                item.char_end + window.char_start
                                if item.char_end is not None
                                else None
                            ),
                            window=window.index,
                        )
                        if absolute.field in window_ambiguous and absolute.outcome == "unresolved":
                            absolute = replace(
                                absolute,
                                outcome="ambiguous",
                                detail=(
                                    f"{absolute.detail}; quote absent from originating "
                                    f"window {window.index} but occurs "
                                    f"{window_ambiguous[absolute.field]} times in full text"
                                ),
                            )
                        outcomes.append(absolute)
                        structure_outcomes.append({**absolute.as_dict(), "window": window.index})
                        if absolute.abstain is not None:
                            structure_flags.append({**absolute.abstain, "window": window.index})
                    row.update(
                        status="ok",
                        code=None,
                        reason=None,
                        claims=len(window_claims),
                        rejections=len(validation.rejections),
                        claims_key=[claim_keys_record(claim) for claim in window_claims],
                    )
                row["split_depth"] = depth
                if parent is not None:
                    row["parent"] = parent
                if reason == CONTEXT_EXCEEDED and depth < config.max_window_splits:
                    pair = split_window(
                        doc.text,
                        window,
                        first_index=next_index + 1,
                        page_map=doc.page_map,
                        token_counter=token_counter,
                    )
                    if pair is not None:
                        left, right = pair
                        next_index += 2
                        row.update(status="split", children=[left.index, right.index])
                        window_rows.append(row)
                        splits.append(
                            {
                                "parent": window.index,
                                "children": [left.index, right.index],
                                "depth": depth + 1,
                                "char_start": window.char_start,
                                "char_end": window.char_end,
                                "boundary": left.char_end,
                            }
                        )
                        queue.extend(
                            [(left, depth + 1, window.index), (right, depth + 1, window.index)]
                        )
                        continue
                window_rows.append(row)
                collected.extend(window_claims)
        deduped, dropped_in_run = dedupe_claims(collected, similarity=config.dedupe_similarity)
        # The same institution-level recognition fact can be quoted from
        # different spans (12B vs 2(f) & 12B, the same grade from overlapping
        # windows). Keep one claim per fact, strongest copy.
        deduped, dropped_recognition = dedupe_recognition_claims(deduped)
        dropped_in_run += dropped_recognition
        # Known keys: the resumed windows' stored claim keys plus (when the row
        # is reused) every claim already attached to it. A focused repeat must
        # never write a second copy of a fact just because it re-read a window.
        known = self._known_claim_keys(reused.id) if reused is not None else None
        if resume is not None:
            known = (
                resume.known
                if known is None
                else (resume.known[0] | known[0], resume.known[1] | known[1])
            )
        if known is not None:
            kept, dropped_prior = filter_known_claims(
                deduped, known, similarity=config.dedupe_similarity
            )
        else:
            kept, dropped_prior = deduped, 0
        derived = derived_accreditation_claims(kept, text=doc.text)
        if known is not None:
            derived, derived_dropped = filter_known_claims(
                derived, known, similarity=config.dedupe_similarity
            )
            dropped_prior += derived_dropped

        # One join per document, after dedupe: overlapping windows can repeat the
        # same printed code, but only one distinct code may identify the entity.
        aishe_join = self._resolve_aishe_join(kept, snapshot=snapshot)
        kept = apply_aishe_join(kept, aishe_join)
        kept, identical_deduped = dedupe_identical_claims(kept)
        dropped_in_run += identical_deduped

        failed_rows = [row for row in window_rows if row.get("status") == "failed"]
        attempted = [row for row in window_rows if row.get("status") in {"ok", "failed"}]
        if attempted and all(row["status"] == "failed" for row in attempted):
            codes = ", ".join(str(row["code"]) for row in failed_rows)
            kept_row = f"; extraction {reused.id} is kept" if reused is not None else ""
            raise ChunkedExtractError(
                len(failed_rows),
                f"snapshot {snapshot.id}: all {len(failed_rows)} window(s) failed ({codes}); "
                f"no extraction recorded this pass{kept_row}",
            )

        # Honest coverage: only successful windows cover anything. A failed
        # window (even after splits) leaves a range unread and must never be
        # summarised as full page coverage.
        ok_rows = [row for row in window_rows if row.get("status") in {"ok", "completed_prior_run"}]
        covered = merge_ranges((int(row["core_start"]), int(row["core_end"])) for row in ok_rows)
        uncovered = uncovered_ranges(covered, 0, plan.total_chars)
        page_spans = _page_spans(doc.page_map)
        pages_covered = sum(
            1 for _page, start, end in page_spans if _range_covered(covered, start, end)
        )
        pages_partial = sum(
            1
            for _page, start, end in page_spans
            if not _range_covered(covered, start, end)
            and any(span_start < end and span_end > start for span_start, span_end in covered)
        )
        pages_uncovered = [
            page
            for page, start, end in page_spans
            if any(span_start < end and span_end > start for span_start, span_end in uncovered)
        ]

        chunk_summary = {
            "mode": "chunked",
            "config": {
                "context_tokens": config.context_tokens,
                "output_tokens": config.output_tokens,
                "prompt_headroom_tokens": config.prompt_headroom_tokens,
                "prompt_overhead_tokens": prompt_overhead,
                "prompt_overhead_source": (
                    "measured" if prompt_overhead is not None else "configured"
                ),
                "chars_per_token": config.chars_per_token,
                "window_chars": plan.window_chars,
                "overlap_chars": plan.overlap_chars,
                "min_window_chars": config.min_window_chars,
                "max_windows_per_document": config.max_windows_per_document,
                "window_strategy": config.window_strategy,
                "max_window_chars": config.max_window_chars,
                "dedupe_similarity": config.dedupe_similarity,
                "max_window_splits": config.max_window_splits,
                "tokenizer": config.tokenizer,
                "tokenizer_model": config.tokenizer_model,
            },
            "token_source": plan.token_source,
            "tokenizer_detail": token_counter.detail if token_counter is not None else None,
            "token_budget": plan.token_budget,
            "max_window_tokens": plan.max_window_tokens,
            "estimated_single_pass_tokens": estimate_input_tokens(
                prompt.text, user_message(doc.text), chars_per_token=config.chars_per_token
            ),
            "window_count": len(windows),
            "strategy": plan.strategy,
            "structural_cuts": plan.structural_cuts,
            "protected_spans": plan.protected_spans,
            "split_structures": plan.split_structures,
            "total_chars": plan.total_chars,
            # truncated = the plan was capped OR anything failed to be read.
            "truncated": plan.truncated or bool(uncovered),
            "budget_exhausted": plan.truncated,
            "incomplete": bool(uncovered),
            "pages_covered": pages_covered,
            "pages_partial": pages_partial,
            "pages_total": plan.pages_total,
            "pages_uncovered": pages_uncovered,
            "covered_ranges": [list(span) for span in covered],
            "uncovered_ranges": [list(span) for span in uncovered],
            "windows": window_rows,
            "failed_windows": [row["index"] for row in failed_rows],
            "split_windows": [row["index"] for row in window_rows if row.get("status") == "split"],
            "splits": splits,
            "deduped_claims": dropped_in_run + dropped_prior,
            "deduped_within_run": dropped_in_run,
            "deduped_against_prior": dropped_prior,
            "resumed": resume is not None,
            "prior_extraction_id": resume.prior_extraction_id if resume else None,
        }
        if reused is not None:
            # A focused re-ask reuses the row instead of appending a copy: its
            # coverage stays the prior row's (this pass read only the hinted
            # windows), and only a failed window can make it incomplete.
            prior = prior_chunking
            chunk_summary.update(
                {
                    "focused": True,
                    "reused_extraction_id": reused.id,
                    "focus": focus.as_structure() if focus is not None else None,
                    "focus_windows": [int(window.index) for window in windows],
                    "planned_windows": plan.window_count,
                    "focused_covered_ranges": [list(span) for span in covered],
                    "pages_covered": prior.get("pages_covered", pages_covered),
                    "pages_partial": prior.get("pages_partial", pages_partial),
                    "pages_uncovered": prior.get("pages_uncovered", pages_uncovered),
                    "covered_ranges": prior.get("covered_ranges", [list(s) for s in covered]),
                    "uncovered_ranges": prior.get("uncovered_ranges", [list(s) for s in uncovered]),
                    # This pass's own failures decide retry; the prior row's
                    # incompleteness stays visible but is the resume path's job.
                    "truncated": bool(failed_rows),
                    "budget_exhausted": False,
                    "incomplete": bool(failed_rows),
                    "prior_truncated": bool(prior.get("truncated")),
                    "prior_incomplete": bool(prior.get("incomplete")),
                }
            )

        if reused is not None:
            extraction = reused
        else:
            extraction = self.extractions.create(
                ExtractionCreate(
                    snapshot_id=snapshot.id,
                    tool=self.tool,
                    tool_version=self.tool_version,
                    model=model,
                    prompt_version=prompt.ref,
                    schema_name=schema.FAMILY,
                    schema_version=schema.schema_version(),
                    page_range=_page_range(doc),
                    text=doc.text,
                    structure={
                        **doc.to_structure(),
                        "family": target.family,
                        "schema_name": schema.FAMILY,
                        "schema_version": schema.schema_version(),
                        "derivation_version": DERIVATION_VERSION,
                        "prompt_sha256": prompt.sha256,
                        "rejections": structure_rejections,
                        "rewrites": structure_rewrites,
                        "outcomes": structure_outcomes,
                        "outcome_counts": _outcome_counts(structure_outcomes),
                        "flags": structure_flags,
                        "flags_by_reason": _flags_by_reason(structure_flags),
                        "adjudications": adjudications,
                        "aishe_join": aishe_join.as_structure(),
                        "identical_claims_deduped": identical_deduped,
                        "chunking": chunk_summary,
                        "sections": _outline_structure(doc),
                        **({"focus": focus.as_structure()} if focus is not None else {}),
                    },
                )
            )
        self._persist_sections(snapshot, doc)

        stored: list[Any] = []
        for claim in [*kept, *derived]:
            adjusted = _attach_bbox_provenance(claim, doc)
            stored.append(
                self.claims.create(adjusted.model_copy(update={"extraction_id": extraction.id}))
            )
        superseded, superseded_without_successor = self._supersede_previous(
            snapshot.id, extraction.id, outcomes
        )

        return ExtractResult(
            target=target,
            extraction_id=extraction.id,
            doc=doc,
            claims=stored,
            rejections=rejections,
            rewrites=rewrites,
            outcomes=outcomes,
            adjudications=adjudications,
            chunking=chunk_summary,
            acquire=acquire_info,
            superseded=superseded,
            superseded_without_successor=superseded_without_successor,
            reused=reused is not None,
        )

    def _resolve_token_counter(self, config: ChunkingConfig) -> TokenCounter:
        """Resolve (and cache) the configured token counter for this pipeline.

        Loading the served GGUF vocabulary is a once-per-process cost. The
        policy decides the fallback: ``auto`` records why it estimated,
        ``measured`` raises :class:`TokenizerUnavailable` when it cannot load
        (invariant 11: an operator asking for exact sizing gets a failure, not
        a silent downgrade).
        """
        key = (
            config.tokenizer,
            config.tokenizer_model,
            config.tokenizer_lib,
            config.chars_per_token,
        )
        if self._token_counter is None or self._token_counter_key != key:
            self._token_counter = config.token_counter()
            self._token_counter_key = key
            logger.info(
                "token sizing: source=%s chars/token=%s detail=%s",
                self._token_counter.source,
                config.chars_per_token,
                self._token_counter.detail,
            )
        return self._token_counter

    # ------------------------------------------------------------------ internals

    def _already_extracted(
        self,
        snapshot_id: int,
        prompt_ref: str,
        model: str | None = None,
        schema_version: str | None = None,
    ) -> bool:
        """Is this snapshot already extracted under the same resume key?

        The key is ``(tool_version, prompt_version, model, schema_version,
        derivation_version)``: the same key SQL selection filters on.
        ``model`` defaults to the model every extracting tier resolves to
        (:meth:`resume_model`); when tiers route to different models it is
        unknowable before the parse and that term is not compared.
        ``schema_version`` defaults to the digest of the family the prompt
        ref names. Derivation always compares: a legacy unstamped row is
        stale exactly once.
        """
        if model is None:
            model = self.resume_model()
        if schema_version is None:
            schema_version = _schema_version_for_prompt(prompt_ref)
        return any(
            extraction_matches_resume_key(
                existing,
                tool_version=self.tool_version,
                prompt_ref=prompt_ref,
                model=model,
                schema_version=schema_version,
            )
            for existing in self.extractions.list_for_snapshot(snapshot_id)
        )

    def resume_model(self) -> str | None:
        """The one model every extracting tier uses, or ``None`` if it varies.

        Only the tiers that actually call the text model count (T0/T1/T2/T2b;
        T3 is the human queue). With tier-dependent models the tier is unknown
        before the parse, so the model cannot be part of the resume key.
        """
        return resume_model_for(self.router, self.policy)

    def pending_resume(self, target: ExtractTarget) -> ChunkResume | None:
        """The resume state a repeat of this snapshot would start from.

        The orchestrator reads it to ledger a partial resume before it runs
        (bounded retry budget), without re-implementing the key logic here.
        """
        prompt = load_prompt(target.family)
        return self._chunk_resume(target.snapshot_id, prompt.ref)

    def latest_extraction(self, target: ExtractTarget) -> ExtractionRecord | None:
        """The latest extraction of this snapshot at the current resume key."""
        prompt = load_prompt(target.family)
        return self._reusable_extraction(target.snapshot_id, prompt.ref)

    def _reusable_extraction(
        self,
        snapshot_id: int,
        prompt_ref: str,
        model: str | None = None,
        schema_version: str | None = None,
    ) -> ExtractionRecord | None:
        """Latest extraction matching the full resume key.

        Same key as :meth:`_already_extracted`; the row is what a focused
        re-ask reuses instead of appending another copy of the document.
        """
        if model is None:
            model = self.resume_model()
        if schema_version is None:
            schema_version = _schema_version_for_prompt(prompt_ref)
        for existing in reversed(self.extractions.list_for_snapshot(snapshot_id)):
            if extraction_matches_resume_key(
                existing,
                tool_version=self.tool_version,
                prompt_ref=prompt_ref,
                model=model,
                schema_version=schema_version,
            ):
                return existing
        return None

    def _known_claim_keys(self, extraction_id: int) -> tuple[set, set]:
        """Dedupe keys of every claim already attached to one extraction.

        Required whenever a focused re-ask reuses a row: without it the same
        fact would be written twice. A claims repository without the listing is
        a configuration error, never a silent duplicate (invariant 11).
        """
        lister = getattr(self.claims, "list_for_extraction", None)
        if not callable(lister):
            raise ExtractError(
                "claims repository does not implement list_for_extraction; "
                "a focused re-ask would duplicate the reused extraction's claims"
            )
        spans: set = set()
        contexts: set = set()
        for claim in lister(extraction_id):
            span_key, context_key = claim_dedupe_keys(claim)
            spans.add(span_key)
            if context_key is not None:
                contexts.add(context_key)
        return spans, contexts

    def _chunk_resume(self, snapshot_id: int, prompt_ref: str) -> ChunkResume | None:
        """Resume state from the latest chunked extraction at this tool version.

        Returns ``None`` when the snapshot has no chunked extraction, so plain
        single-pass records keep the legacy skip behaviour untouched. Completed
        windows are keyed by their absolute span — never by index — so a config
        change between runs cannot mistake one window for another. Windows the
        prior run recorded as ``failed`` are what a rerun retries.
        """
        # Chunk resume at the full resume key: windows a stale derivation
        # completed are re-derived, never replayed as current work.
        schema_version = _schema_version_for_prompt(prompt_ref)
        for record in reversed(self.extractions.list_for_snapshot(snapshot_id)):
            if not extraction_matches_resume_key(
                record,
                tool_version=self.tool_version,
                prompt_ref=prompt_ref,
                model=None,
                schema_version=schema_version,
            ):
                continue
            chunking = (record.structure or {}).get("chunking")
            if not isinstance(chunking, Mapping) or chunking.get("mode") != "chunked":
                return None
            completed: dict[tuple[int, int], dict[str, Any]] = {}
            keys: list[Mapping[str, Any]] = []
            has_failures = False
            for row in chunking.get("windows") or []:
                if not isinstance(row, Mapping):
                    continue
                status = row.get("status")
                start, end = row.get("char_start"), row.get("char_end")
                if status == "failed":
                    has_failures = True
                if (
                    status in {"ok", "completed_prior_run"}
                    and isinstance(start, int)
                    and isinstance(end, int)
                ):
                    completed[(start, end)] = dict(row)
                for item in row.get("claims_key") or []:
                    if isinstance(item, Mapping):
                        keys.append(item)
            return ChunkResume(
                prior_extraction_id=record.id,
                completed=completed,
                known=known_claim_keys(keys),
                has_failures=has_failures,
            )
        return None

    def _model_for(self, purpose: str) -> str | None:
        profile = self.router.models.profiles.get(purpose)
        return profile.model if profile else None

    def _resolve_aishe_join(
        self, claims: Sequence[ClaimCreate], *, snapshot: SnapshotRecord
    ) -> AisheJoin:
        """Join a printed AISHE code to exactly one entity, or record why not.

        The lookup is the repository's exact, normalised query over
        ``entities.aishe_code``: no name is compared, no near code is accepted.
        A document that prints a code without a wired entity repository is a
        configuration error, not a silently skipped join (invariant 11).
        """
        if not any(claim.predicate == "accreditation.aishe_code" for claim in claims):
            return AisheJoin(
                status="no_code",
                snapshot_id=snapshot.id,
                document_id=snapshot.document_id,
            )
        if self.entities is None:
            raise ExtractError(
                f"snapshot {snapshot.id}: an AISHE code was extracted but no entity "
                "repository is wired for the exact join"
            )
        return resolve_aishe_join(
            claims,
            lookup=self.entities.find_by_aishe_code,
            snapshot_id=snapshot.id,
            document_id=snapshot.document_id,
        )

    def _supersede_previous(
        self,
        snapshot_id: int,
        extraction_id: int,
        outcomes: Sequence[Any] | None = None,
    ) -> tuple[list[int], int]:
        """Retire this snapshot's older active claims for the predicates just written.

        A re-extraction is append-only evidence: the new extraction is stored,
        then the previous active claims with the same ``(entity, predicate)``
        are pointed at the new ones through ``superseded_by`` (invariant 8).
        Values are never mutated. A claims repository without that operation is
        a configuration error, not a reason to silently keep duplicate copies.

        Every predicate this extraction attempted (any outcome, resolved or
        rejected alike) is handed to the repository with the current derivation
        version: a stale predecessor for an attempted-but-unemitted predicate is
        retired by the new outcome even though no fresh claim replaces it
        (derivation v6; the claim-2346 shape). Since derivation v10 a retired
        predecessor points only at a same-predicate successor minted here;
        with none it retires in place (``retired_at``, pointer NULL) and the
        count rides back as the second return value. Fields not attempted
        keep their predecessors.
        """
        method = getattr(self.claims, "supersede_previous", None)
        if method is None:
            raise ExtractError(
                "claims repository does not implement supersede_previous; "
                "re-extraction would leave duplicate unsuperseded claims"
            )
        attempted = sorted(
            {
                str(getattr(item, "predicate", "") or "")
                for item in outcomes or ()
                if getattr(item, "predicate", None)
            }
        )
        try:
            superseded = list(
                method(
                    snapshot_id,
                    extraction_id,
                    attempted_predicates=attempted,
                    current_derivation_version=DERIVATION_VERSION,
                )
            )
        except TypeError as exc:
            raise ExtractError(
                "claims repository supersede_previous does not accept the "
                "attempted-field supersession arguments; re-extraction would "
                "leave stale predecessors live"
            ) from exc
        # Repositories that retire without a same-predicate successor
        # (derivation v10) record the count on ``last_superseded_without_successor``;
        # fakes without it report zero honestly.
        without_successor = int(getattr(self.claims, "last_superseded_without_successor", 0) or 0)
        return superseded, without_successor

    def _adjudicate(self, claims: list[ClaimCreate], text: str) -> list[dict[str, Any]]:
        if self.adjudicator is None or not claims:
            return []
        items = [
            {
                "key": f"{claim.predicate}:{claim.char_start}:{claim.char_end}",
                "field": claim.predicate,
                "value": claim.value,
                "quote": claim.quote,
            }
            for claim in claims
        ]
        decisions = self.adjudicator.adjudicate(items, text=text)
        return [
            {"field": item.get("field"), "verdict": verdict.model_dump()}
            for item, verdict in decisions
        ]

    def _persist_sections(self, snapshot: SnapshotRecord, doc: ExtractedDoc) -> None:
        """Persist the outline tree for the snapshot's document (W8).

        Derived structure, written wholesale. Only a **non-empty** tree is
        written: a no-headings document must never clear a tree a prior
        snapshot produced, and an empty write would look like data loss in the
        review UI. ``self.sections is None`` keeps the outline audit-only (it
        still rides in ``structure_json``).
        """
        repo = self.sections
        canonical = doc.canonical
        if repo is None or canonical is None or not canonical.outline:
            return
        nodes = [
            SectionNodeCreate(
                node_key=node.node_key,
                level=node.level,
                title=node.title,
                char_start=node.char_start,
                char_end=node.char_end,
                heading_char_start=node.heading_char_start,
                heading_char_end=node.heading_char_end,
                page_no=node.page_no,
                bbox=list(node.bbox) if node.bbox is not None else None,
                parent_key=node.parent_key,
            )
            for node in canonical.outline
        ]
        repo.replace_for_document(
            SectionTreeWrite(
                document_id=snapshot.document_id,
                extractor=canonical.outline_extractor or "heuristic",
                extractor_version=f"{doc.tool}:{doc.tool_version or 'unknown'}",
                nodes=nodes,
            )
        )


def _doc_section_bounds(doc: ExtractedDoc) -> tuple[tuple[Any, ...] | None, str | None]:
    """The document's section bounds for the resolver, plus their extractor.

    W8 prefers the outline tree (``SectionGeometry`` bounds carrying level and
    a root→leaf breadcrumb); a document with no tree keeps the flat W7
    heuristic bounds, recorded as ``section_source: heuristic`` so a degraded
    run stays visible. Both are ``None`` when no heading was found.
    """
    canonical = doc.canonical
    if canonical is None:
        return None, None
    if canonical.outline:
        return outline_to_sections(canonical.outline), "outline"
    if canonical.sections:
        return canonical.sections, "heuristic"
    return None, None


def _section_source(doc: ExtractedDoc) -> str | None:
    """Which extractor produced the bounds used for the section rung."""
    _bounds, source = _doc_section_bounds(doc)
    return source


def _outline_structure(doc: ExtractedDoc) -> dict[str, Any] | None:
    """Audit summary of the outline in ``extractions.structure_json``."""
    canonical = doc.canonical
    if canonical is None:
        return None
    if not canonical.outline and not canonical.outline_diagnostic:
        return None
    return outline_summary(
        canonical.outline,
        extractor=canonical.outline_extractor or "heuristic",
        diagnostic=canonical.outline_diagnostic,
    )


def _outline_starts(doc: ExtractedDoc) -> tuple[int, ...]:
    """Heading offsets for chunk cuts at section boundaries."""
    canonical = doc.canonical
    if canonical is None or not canonical.outline:
        return ()
    return tuple(sorted({node.char_start for node in canonical.outline}))


#: Hints the gap-fill context builder writes: "window 7", "pages 12-14",
#: "section '<title>', page 3". Only the first two name a locatable range.
_WINDOW_HINT_RE = re.compile(r"\bwindow\s+(\d+)", re.IGNORECASE)
_PAGE_HINT_RE = re.compile(r"\bpages?\s+(\d+)(?:\s*[-\u2013]\s*(\d+))?", re.IGNORECASE)


def _windows_for_focus(
    windows: Sequence[TextWindow],
    focus: ExtractFocus,
    prior_windows: Sequence[Mapping[str, Any]] = (),
) -> list[TextWindow]:
    """Windows a focused re-ask's hint names; empty when the hint is not locatable.

    A focused re-ask reuses the prior extraction row, so narrowing the read
    loses no coverage record: the row already owns the whole document. A
    section title alone never narrows (it is not an offset we can trust); an
    explicit window index or page range does. A window index is resolved to
    the prior row's char span when that row exists, so a config change between
    runs cannot point the re-ask at a different window.
    """
    prior_by_index = {
        row.get("index"): (
            row.get("core_start", row.get("char_start")),
            row.get("core_end", row.get("char_end")),
        )
        for row in prior_windows
        if isinstance(row, Mapping)
    }
    indexes: set[int] = set()
    spans: list[tuple[int, int]] = []
    pages: set[int] = set()
    for hint in focus.hints:
        for match in _WINDOW_HINT_RE.finditer(hint):
            index = int(match.group(1))
            span = prior_by_index.get(index)
            if span and isinstance(span[0], int) and isinstance(span[1], int):
                spans.append((span[0], span[1]))
            else:
                indexes.add(index)
        for match in _PAGE_HINT_RE.finditer(hint):
            start = int(match.group(1))
            end = int(match.group(2) or start)
            pages.update(range(start, end + 1))
    if not indexes and not spans and not pages:
        return []
    return [
        window
        for window in windows
        if window.index in indexes
        or (pages and pages.intersection(window.pages or window.core_pages))
        or any(window.core_start < end and window.core_end > start for start, end in spans)
    ]


def _render_outline_lines(nodes: Sequence[OutlineNode], limit: int = 200) -> list[str]:
    lines: list[str] = []
    for node in nodes:
        if len(lines) >= limit:
            lines.append(f"... ({len(nodes) - limit} more headings omitted)")
            break
        indent = "  " * (node.level - 1)
        page = f" (page {node.page_no})" if node.page_no else ""
        lines.append(f"{indent}- {node.title}{page}")
    return lines


def _document_sections_metadata(doc: ExtractedDoc) -> str | None:
    """The outline as prompt metadata (never quotable document text)."""
    canonical = doc.canonical
    if canonical is None or not canonical.outline:
        return None
    lines = _render_outline_lines(canonical.outline)
    return "\n".join(lines)


def _prompt_overhead_tokens(
    prompt_text: str,
    counter: TokenCounter | None,
    *,
    document_sections: str | None = None,
    focus: str | None = None,
) -> int | None:
    """Tokens one call spends before its window body, or ``None`` if unmeasured.

    The system prompt plus the user-turn envelope (delimiters + outline
    metadata) with an empty body is the fixed per-call cost. Only the served
    tokenizer can measure it: with the conservative estimate the configured
    ``prompt_headroom_tokens`` stays the reserve, because an estimate cannot
    tell the prompt apart from the body and the ratio already carries the
    safety margin for both.
    """
    if counter is None or counter.source != "measured":
        return None
    envelope = user_message("", document_sections=document_sections, focus=focus)
    return counter.count(prompt_text) + counter.count(envelope)


def _window_sections_metadata(index: SectionIndex | None, window: TextWindow) -> str | None:
    """Window breadcrumb + the headings the window actually contains.

    The breadcrumb is the section chain in effect at the window's owned start;
    the listed headings are those fully inside the window, so the model sees
    where it is without the metadata ever being quotable text (validation
    resolves quotes against the window body only).
    """
    if index is None or not len(index):
        return None
    breadcrumb = index.breadcrumb(window.core_start)
    lines: list[str] = []
    if breadcrumb:
        lines.append(f"window breadcrumb: {' > '.join(breadcrumb)}")
    inner = index.inside(window.char_start, window.char_end)
    if not inner and not lines:
        return None
    lines.extend(_render_outline_lines(inner))
    return "\n".join(lines)


def _window_scope_bounds(
    doc: ExtractedDoc, window: TextWindow
) -> tuple[list[PageSpan] | None, list[Any] | None]:
    """Window-relative page/section bounds for the chunked validation path.

    Validation resolves against the window's verbatim slice, so every bound is
    clipped to the window and shifted by its start; the claims' spans are
    window-relative until ``to_absolute_offsets`` shifts them (the qualifier's
    ``scope_char_start``/``scope_char_end`` shift with it). A section counts
    only when its printed heading lies fully inside the window: a heading the
    model never saw cannot scope a quote, so a section that started in an
    earlier window is dropped, never clipped at the heading. W8 outline bounds
    (level + breadcrumb) are preferred; the flat W7 heuristic bounds are the
    fallback and keep their shape.
    """
    pages: list[PageSpan] = []
    for span in doc.page_map:
        start = max(span.char_start, window.char_start)
        end = min(span.char_end, window.char_end)
        if end > start:
            pages.append(
                PageSpan(
                    page=span.page,
                    char_start=start - window.char_start,
                    char_end=end - window.char_start,
                )
            )
    sections: list[Any] = []
    if doc.canonical is not None:
        bounds = (
            outline_to_sections(doc.canonical.outline)
            if doc.canonical.outline
            else doc.canonical.sections
        )
        for section in bounds:
            if (
                window.char_start <= section.heading_char_start
                and section.heading_char_end <= window.char_end
            ):
                sections.append(
                    replace(
                        section,
                        heading_char_start=section.heading_char_start - window.char_start,
                        heading_char_end=section.heading_char_end - window.char_start,
                        char_start=section.char_start - window.char_start,
                        char_end=min(section.char_end, window.char_end) - window.char_start,
                    )
                )
    return (pages or None), (sections or None)


def _attach_bbox_provenance(claim: ClaimCreate, doc: ExtractedDoc) -> ClaimCreate:
    """Attach resolved page bboxes to the claim qualifier.

    The quote already resolved against the canonical text in ``validate``; this
    projects the same offsets onto the source geometry. A multi-span quote keeps
    every box; it is never collapsed into one box that covers the gap.

    A row-scoped claim also carries the **row** span (label cell through value
    cell), so a reviewer can see that this number belongs to this row.
    """
    if doc.canonical is None:
        return _attach_engine_provenance(claim, doc)
    qualifier = dict(claim.qualifier or {})
    if claim.char_start is not None and claim.char_end is not None:
        hits = doc.canonical.bboxes(claim.char_start, claim.char_end)
        if hits:
            qualifier["bboxes"] = [hit.as_dict() for hit in hits]
            qualifier["bbox"] = list(hits[0].bbox)
            qualifier["page_no"] = hits[0].page_no
            granularities = {hit.granularity for hit in hits}
            qualifier["bbox_granularity"] = (
                hits[0].granularity if len(granularities) == 1 else doc.bbox_granularity
            )
            qualifier["bbox_multi_span"] = len(hits) > 1
    row_start = qualifier.get("row_char_start")
    row_end = qualifier.get("row_char_end")
    if isinstance(row_start, int) and isinstance(row_end, int) and row_end > row_start:
        row_hits = doc.canonical.bboxes(row_start, row_end)
        if row_hits:
            qualifier["row_bboxes"] = [hit.as_dict() for hit in row_hits]
            qualifier["row_bbox"] = list(row_hits[0].bbox)
            pages = {hit.page_no for hit in row_hits}
            if len(pages) == 1:
                qualifier["row_page_no"] = row_hits[0].page_no
    if doc.tables:
        qualifier["table_cells_uncertain"] = any(
            table.column_header_uncertain for table in doc.tables
        )
    return _attach_engine_provenance(claim.model_copy(update={"qualifier": qualifier}), doc)


def _attach_engine_provenance(claim: ClaimCreate, doc: ExtractedDoc) -> ClaimCreate:
    """Record the OCR engine that read the claim's page (W7, D18 visibility).

    Additive only, keyed on the acquire-owned ``ExtractedDoc.engine_meta``:
    born-digital tiers carry ``None`` and are untouched. An OCR claim records
    engine + engine_version + model_ids + device in its qualifier, and the
    page's measured flags (conjunct risk, dropped low-confidence boxes,
    normalised Devanagari digits) — a mixed-engine corpus stays auditable.
    """
    engine_meta = doc.engine_meta
    if not engine_meta:
        return claim
    qualifier = dict(claim.qualifier or {})
    qualifier["ocr_engine"] = engine_meta.get("engine")
    qualifier["ocr_engine_version"] = engine_meta.get("engine_version")
    qualifier["ocr_model_ids"] = engine_meta.get("model_ids")
    qualifier["ocr_device"] = engine_meta.get("device")
    qualifier["ocr_device_reason"] = engine_meta.get("device_reason")
    # The requested device is not evidence: carry the verified provider
    # assignment too (rapidocr builds CUDA-compute sessions and proves it).
    execution = engine_meta.get("execution") or {}
    qualifier["ocr_device_actual"] = execution.get("device_actual")
    qualifier["ocr_node_assignment"] = execution.get("node_assignment")
    qualifier["ocr_granularity"] = engine_meta.get("granularity")
    page_no = qualifier.get("page_no")
    for row in engine_meta.get("pages") or []:
        if isinstance(row, dict) and row.get("page") == page_no:
            qualifier["conjunct_risk"] = row.get("conjunct_risk")
            qualifier["ocr_dropped_low_confidence"] = row.get("dropped_low_confidence")
            qualifier["devanagari_digits_normalized"] = row.get("devanagari_digits_normalized")
            break
    return claim.model_copy(update={"qualifier": qualifier})


def _apply_adjudications(claim: ClaimCreate, adjudications: list[dict[str, Any]]) -> ClaimCreate:
    key = f"{claim.predicate}:{claim.char_start}:{claim.char_end}"
    for decision in adjudications:
        verdict = decision.get("verdict") or {}
        if decision.get("field") != claim.predicate:
            continue
        corrected_value = verdict.get("corrected_value") or {}
        corrected_quote = (verdict.get("corrected_quote") or {}).get("value")
        if corrected_value.get("value") is not None:
            if corrected_quote and corrected_quote != claim.quote:
                continue  # a new quote needs re-validation; never splice silently
            return claim.model_copy(update={"value": corrected_value["value"]})
        supported = verdict.get("supported") or {}
        if supported.get("value") is False:
            logger.warning("T3 adjudication rejected claim %s; halving confidence", key)
            return claim.model_copy(update={"confidence": claim.confidence * 0.5})
    return claim


def _acquire_info(provenance: Any) -> dict[str, Any]:
    """Normalised parse provenance for run summaries (W10 parse cache)."""
    info = dict(provenance.as_dict())
    reason = getattr(provenance, "reason", None)
    if reason is not None:
        info.setdefault("reason", reason)
    if info.get("reason") == "missing_parse_cache":
        info["mode"] = "cache_only"
    info["cache_hit"] = info.get("mode") == "cache"
    pages = getattr(provenance, "pages", None)
    if pages is None:
        pages = (getattr(provenance, "info", None) or {}).get("pages")
    if pages is not None:
        info["pages"] = int(pages)
    return info


def _page_range(doc: ExtractedDoc) -> str | None:
    if not doc.page_map:
        return None
    pages = [span.page for span in doc.page_map]
    return f"{min(pages)}-{max(pages)}"


def _outcome_counts(structure_outcomes: list[dict[str, Any]]) -> dict[str, int]:
    """Per-outcome counts over every window's merged per-field results."""
    counts: dict[str, int] = {}
    for outcome in structure_outcomes:
        key = str(outcome.get("outcome"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _flags_by_reason(flags: list[dict[str, Any]]) -> dict[str, int]:
    """Count structured abstain flags by reason code across windows."""
    counts: dict[str, int] = {}
    for flag in flags:
        reason = str(flag.get("reason_code") or "unclassified")
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


# --------------------------------------------------------------------------- router


def build_router(
    models: ModelsConfig | None = None,
    *,
    mock: bool = False,
    fixtures_dir: str | Path | None = None,
    sink: Any | None = None,
) -> ModelRouter:
    """Router factory. ``mock=True`` is the offline/CI path (recorded fixtures)."""
    if models is None:
        models = get_registry().models
    if not mock:
        return ModelRouter(models, sink=sink)
    return ModelRouter(mock_models(models, fixtures_dir=fixtures_dir), sink=sink)


def mock_models(models: ModelsConfig, *, fixtures_dir: str | Path | None = None) -> ModelsConfig:
    """Re-point every profile at the replay provider, keeping prompt semantics."""
    directory = fixtures_dir
    if directory is None:
        provider = models.providers.get("mock")
        directory = provider.fixtures_dir if provider else None
    if not directory:
        raise ExtractError(
            "no replay fixtures directory configured: pass fixtures_dir or declare "
            "providers.mock.fixtures_dir in config/models.yaml"
        )
    payload = models.model_dump()
    payload["providers"]["mock"] = ProviderConfig(
        kind="replay", fixtures_dir=str(directory)
    ).model_dump()
    for profile in payload["profiles"].values():
        profile["provider"] = "mock"
        if not profile.get("model"):
            profile["model"] = "mock-model"
    return ModelsConfig.model_validate(payload)


def run_extract(
    targets: list[ExtractTarget],
    *,
    database: Any,
    store: SnapshotStore,
    registry: Registry | None = None,
    router: ModelRouter | None = None,
    mock: bool = False,
    fixtures_dir: str | Path | None = None,
    **pipeline_kwargs: Any,
) -> list[ExtractResult]:
    """Convenience entrypoint for ``make extract`` / the future CLI command."""
    registry = registry or get_registry()
    router = router or build_router(registry.models, mock=mock, fixtures_dir=fixtures_dir)
    from fmd.db.repositories import ProgrammesRepo
    from fmd.orchestrate.plan import programme_evidence_provider, seat_matrix_predicates

    # Same admission gates as the orchestrator route: the acquired text is
    # checked for MLT relevance and institution programme evidence before any
    # model call, whatever planned this document.
    admission = AdmissionPolicy.from_config(
        registry.plan,
        programme_evidence=programme_evidence_provider(
            programmes=ProgrammesRepo(database),
            claims=ClaimsRepo(database),
            entities=EntitiesRepo(database),
            seat_matrix_predicates=seat_matrix_predicates(registry.enabled_sources()),
        ),
    )
    pipeline = ExtractPipeline(
        router,
        snapshots=SnapshotsRepo(database),
        extractions=ExtractionsRepo(database),
        claims=ClaimsRepo(database),
        store=store,
        sections=SectionsRepo(database),
        entities=EntitiesRepo(database),
        predicates=registry.predicates,
        admission=admission,
        **pipeline_kwargs,
    )
    return pipeline.run_batch(targets)


def snapshot_for_test(snapshot_id: int, entity_id: int, family: str) -> ExtractTarget:
    """Small helper kept for scripts/tests that build targets from config."""
    return ExtractTarget(snapshot_id=snapshot_id, entity_id=entity_id, family=family)


def describe_snapshot(snapshot: SnapshotRecord) -> dict[str, Any]:
    return {
        "id": snapshot.id,
        "document_id": snapshot.document_id,
        "sha256": snapshot.sha256,
        "content_type": snapshot.content_type,
        "fetched_at": snapshot.fetched_at.isoformat() if snapshot.fetched_at else None,
    }


def _page_spans(page_map: Sequence[Any] | None) -> list[tuple[int, int, int]]:
    """``(page, char_start, char_end)`` for every mapped page, in order."""
    spans: list[tuple[int, int, int]] = []
    for span in page_map or ():
        page = getattr(span, "page", None)
        start = getattr(span, "char_start", None)
        end = getattr(span, "char_end", None)
        if page is None or start is None or end is None:
            continue
        spans.append((int(page), int(start), int(end)))
    return spans


def _range_covered(ranges: Sequence[tuple[int, int]], start: int, end: int) -> bool:
    """Is every char of ``[start, end)`` inside the merged ``ranges``?"""
    if end <= start:
        return True
    cursor = start
    for span_start, span_end in ranges:
        if span_end <= cursor:
            continue
        if span_start > cursor:
            return False
        cursor = max(cursor, span_end)
        if cursor >= end:
            return True
    return cursor >= end
