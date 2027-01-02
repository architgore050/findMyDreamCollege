"""Thin, typed repositories. The only place SQL strings live (besides migrations).

Repositories do not compute scores, validate spans or make product decisions;
they persist and read rows. Callers own transactions per method via the pooled
connection context.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fmd.acquire.errors import ACQUISITION_FAILED_PREFIX
from fmd.db.connection import Database, DatabaseError
from fmd.domains import best_entity_match, normalise_host, seed_variants
from fmd.identifiers import compact_aishe_code
from fmd.net.policy import get_fetch_policy

#: SQL predicate matching the plan reasons the planner itself writes (bare
#: codes from crawl, stamped codes from a planning pass, or no reason at all).
#: Free prose written by human review never matches, so a re-plan can never
#: overwrite a manual decision. Literal ``%`` is doubled: psycopg formats the
#: whole statement when the query carries parameters.
_PLANNER_SHAPED_REASON = (
    "(plan_reason IS NULL OR plan_reason LIKE '%%|plan_v%%' "
    "OR plan_reason LIKE 'plan_v%%' "
    "OR plan_reason IN ('family_undetected', 'family_undetected_text', "
    "'family_undetected_no_text', 'not_programme_evidence', 'ambiguous_family', "
    "'entity_undetected', 'entity_unresolved', 'entity_ambiguous', "
    "'no_plausible_family') "
    "OR plan_reason LIKE 'unsupported_family:%%')"
)


class RowModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


def _json(value: Any) -> Jsonb | None:
    return None if value is None else Jsonb(value)


# --------------------------------------------------------------------------- records


class CountrySeed(RowModel):
    code: str
    name: str
    enabled: bool
    currency: str
    tier: str
    languages: list[str] = Field(default_factory=list)
    capabilities: dict[str, Any] | None = None


class CountryRecord(CountrySeed):
    updated_at: datetime | None = None


class SourceSeed(RowModel):
    id: str
    name: str
    base_url: str | None = None
    kind: str
    format: str
    cadence_days: int
    trust: str
    adapter: str
    enabled: bool
    notes: str | None = None
    requires_manual_review: bool = False
    seeds: list[str] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)


class SourceRecord(SourceSeed):
    updated_at: datetime | None = None


class SourceExclusionSeed(RowModel):
    id: str
    name: str
    reason: str


class EntityCreate(RowModel):
    kind: Literal["institution", "programme", "hospital", "exam", "lender", "city"]
    canonical_name: str
    country: str | None = None
    state: str | None = None
    city: str | None = None
    status: str = "active"
    normalised_name: str | None = None
    blocking_key: str | None = None
    # Inventory facts (migration 0004): the website the institution publishes
    # and the type band the inventory source states. Both stay NULL when the
    # source is silent — never guessed.
    website_url: str | None = None
    institution_type: str | None = None
    #: AISHE code (migration 0016): the identifier shared by the UGC inventory,
    #: AISHE reports and NAAC results PDFs. NULL means unknown, never guessed.
    aishe_code: str | None = None


class EntityRecord(EntityCreate):
    id: int
    merged_into_entity_id: int | None = None
    merged_at: datetime | None = None
    created_at: datetime | None = None


class AliasCreate(RowModel):
    entity_id: int
    alias: str
    alias_type: Literal[
        "acronym", "former_name", "transliteration", "misspelling", "local_name", "manual"
    ]
    source_id: str | None = None
    confidence: float | None = 1.0
    span_start: int | None = None
    span_end: int | None = None
    quote: str | None = None
    source_document_id: int | None = None
    source_extraction_id: int | None = None
    confirmed_by: str | None = None
    confirmed_at: datetime | None = None


AliasReviewStatus = Literal["pending", "confirmed", "rejected"]


class AliasRecord(AliasCreate):
    id: int
    # Review-console state machine (migration 0008). Pending is the default for
    # every mined suggestion; only a human action moves it.
    review_status: AliasReviewStatus = "pending"


class ERAuditCreate(RowModel):
    """One append-only merge/non-merge decision (brief §10)."""

    subject_entity_id: int
    candidate_entity_id: int
    band: Literal["accept", "reject", "adjudicate"]
    score: float
    features: dict[str, Any] = Field(default_factory=dict)
    thresholds_version: str
    model: str | None = None
    model_verdict: str | None = None
    model_reason: str | None = None
    decided_by: Literal["auto", "model", "human"]
    claims_hash: str | None = None


class ERAuditRecord(ERAuditCreate):
    id: int
    created_at: datetime | None = None


@dataclass(frozen=True)
class UnmergeResult:
    """Outcome of :meth:`EntitiesRepo.unmerge`.

    A conflict is a *result*, not an exception: nothing is moved and ``drift``
    lists every piece of evidence that no longer matches what the merge moved.
    The pair is iterable as ``(entity, audit)`` so existing callers that unpack
    two values keep working.
    """

    entity: EntityRecord
    audit: ERAuditRecord | None = None
    conflict: bool = False
    drift: tuple[str, ...] = ()
    moved_back: dict[str, list[int]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.conflict

    def __iter__(self):
        yield self.entity
        yield self.audit


DocumentRole = Literal["inventory", "navigation", "evidence"]


class DocumentUpsert(RowModel):
    url: str
    domain: str
    kind: str | None = None
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    etag: str | None = None
    last_modified: datetime | None = None
    robots_decision: str | None = None
    robots_checked_at: datetime | None = None
    http_status: int | None = None
    http_method: Literal["GET", "POST"] = "GET"
    http_body: dict[str, Any] | None = None
    request_headers: dict[str, Any] | None = None

    # Crawl/extract plan, persisted as columns (migration 0003). ``plan_state`` is
    # planned | linked | needs_review | abstained; a null ``entity_id`` with state
    # ``needs_review`` is an abstention a human must resolve, never a guess.
    source_id: str | None = None
    extraction_family: str | None = None
    entity_id: int | None = None
    plan_state: (
        Literal["planned", "linked", "needs_review", "abstained", "not_applicable"] | None
    ) = None
    plan_confidence: float | None = None
    plan_reason: str | None = None
    # What this document *is* (migration 0004). ``None`` on an update means
    # "leave the stored role alone"; a fresh insert becomes ``evidence``.
    role: DocumentRole | None = None

    # Dedupe decision (migration 0007). Written after the decision is made so a
    # dropped document keeps the justification even though it has no snapshot.
    text_sha256: str | None = None
    dedupe_mode: Literal["exact", "simhash", "identity"] | None = None
    dedupe_basis: Literal["raw_bytes", "extracted_text", "identity"] | None = None
    dedupe_similarity: float | None = None
    dedupe_reason: str | None = None
    dedupe_compared_document_id: int | None = None
    dedupe_simhash: str | None = None

    @classmethod
    def from_document_ref(cls, ref: Any, *, domain: str | None = None) -> DocumentUpsert:
        """Accept a ``DocumentRef`` (keeping POST shape from ``metadata``).

        WS-C adapters put ``request_method`` / ``request_body`` /
        ``request_headers`` in ``DocumentRef.metadata``. Persisting that shape is
        what makes an admin-ajax POST source replayable.
        """
        metadata = getattr(ref, "metadata", None) or {}
        method = str(metadata.get("request_method") or metadata.get("http_method") or "GET").upper()
        if method not in {"GET", "POST"}:
            raise ValueError(f"unsupported request method {method!r} (GET or POST)")
        body = metadata.get("request_body", metadata.get("http_body"))
        headers = metadata.get("request_headers") or metadata.get("headers")
        host = domain
        if host is None:
            from urllib.parse import urlsplit

            host = (urlsplit(getattr(ref, "url", "")).hostname or "").lower()
        if not host:
            raise ValueError(f"cannot derive a domain for {getattr(ref, 'url', ref)!r}")
        return cls(
            url=ref.url,
            domain=host,
            source_id=getattr(ref, "source_id", None),
            http_method=method,
            http_body=body if isinstance(body, dict) else None,
            request_headers=headers if isinstance(headers, dict) else None,
        )


class DocumentRecord(DocumentUpsert):
    id: int


class InstitutionDomainSeed(RowModel):
    """A registrable domain discovered from an inventory website field."""

    domain: str
    seed_url: str
    entity_id: int | None = None
    discovered_by: str | None = None
    priority: int = 0
    reason: str | None = None


class InstitutionDomainRecord(InstitutionDomainSeed):
    state: Literal["pending", "queued", "planned", "skipped"] = "pending"
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    last_queued_at: datetime | None = None
    #: Recrawl bookkeeping (migration 0016): when the domain was last marked
    #: planned and under which registry cap fingerprint.
    last_crawled_at: datetime | None = None
    caps_version: str | None = None
    #: Bounded retry bookkeeping (migration 0028): failed crawl turns since the
    #: last successful/advancing one, the cooldown stamp before the domain is
    #: admitted again, and whether its BFS cursor is incomplete (admit first).
    attempts: int = 0
    retry_after: datetime | None = None
    resume_pending: bool = False


class SnapshotCreate(RowModel):
    document_id: int
    sha256: str
    bytes_path: str
    fetched_at: datetime | None = None
    fetcher_tier: str | None = None
    content_type: str | None = None
    headers: dict[str, Any] | None = None
    #: sha256 of the normalised text the dedupe decision used (migration 0007).
    text_sha256: str | None = None
    #: Which bytes the decision was made over: raw_bytes | extracted_text | identity.
    dedupe_basis: str | None = None


class SnapshotRecord(SnapshotCreate):
    id: int


class ExtractionCreate(RowModel):
    snapshot_id: int
    tool: str
    tool_version: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    #: Producer stamp (migration 0033): the extraction family schema that
    #: produced this row and its content-addressed version. Both ``None`` on
    #: legacy rows and deterministic ingest rows with no family schema --
    #: an honest unknown, never a guessed backfill.
    schema_name: str | None = None
    schema_version: str | None = None
    page_range: str | None = None
    text: str
    structure: dict[str, Any] | None = None


class ExtractionRecord(ExtractionCreate):
    id: int
    created_at: datetime | None = None


class SectionNodeCreate(RowModel):
    """One heading of a document's section tree (W8 section-structure).

    ``node_key`` is the 1-based ordinal in document order (stable across
    re-derivations of the same text); ``parent_key`` refers to the parent's
    ``node_key`` and is resolved to a database id on insert.
    """

    node_key: int
    level: int
    title: str
    char_start: int
    char_end: int
    heading_char_start: int
    heading_char_end: int
    page_no: int | None = None
    bbox: list[float] | None = None
    parent_key: int | None = None


class SectionTreeWrite(RowModel):
    """A whole-tree write: sections are derived structure, replaced wholesale."""

    document_id: int
    extractor: str
    extractor_version: str | None = None
    nodes: list[SectionNodeCreate]


class SectionNodeRecord(SectionNodeCreate):
    """A persisted heading; ``id``/``parent_id`` are database identities."""

    id: int
    document_id: int
    parent_id: int | None = None


Method = Literal["extracted", "derived", "modelled", "user_provided"]


class ClaimCreate(RowModel):
    extraction_id: int
    entity_id: int
    predicate: str
    value: Any
    unit: str | None = None
    qualifier: dict[str, Any] | None = None
    quote: str
    char_start: int
    char_end: int
    confidence: float = 1.0
    observed_at: datetime | None = None
    method: Method = "extracted"


VerificationStatus = Literal["unverified", "supported", "rejected"]


class ClaimVerification(RowModel):
    """The only claim columns a verifier may write (migration 0005).

    ``status`` is the final disposition. The verifier's raw verdict
    (``supported | contradicted | absent | wrong_field``), the prompt version,
    whether a repair was attempted, and any ``corrected_quote`` live in
    ``notes`` because they must stay reviewable without changing the claim.
    """

    status: VerificationStatus
    verified_by: str | None = None
    verified_at: datetime | None = None
    notes: dict[str, Any] | None = None


class ClaimRecord(ClaimCreate):
    id: int
    superseded_by: int | None = None
    #: Retirement without a same-predicate successor (migration 0035):
    #: superseded_by stays NULL, so this marker is what excludes the row
    #: from active-claim queries. ``None`` on every live claim.
    retired_at: datetime | None = None
    verification_status: VerificationStatus = "unverified"
    verified_by: str | None = None
    verified_at: datetime | None = None
    verification_notes: dict[str, Any] | None = None


class ClaimEvidence(ClaimRecord):
    url: str
    fetched_at: datetime | None = None
    sha256: str
    snapshot_id: int
    # Which fetch tier produced the snapshot (ladder diagnostic, review console).
    fetcher_tier: str | None = None
    # The snapshot's document, when the evidence query joined it (the
    # verifier-rejection window query does; older evidence queries leave
    # it honestly unknown rather than guessing).
    document_id: int | None = None


class ClaimEvidencePage(RowModel):
    items: list[ClaimEvidence]
    total: int


class ClaimReviewPage(RowModel):
    """Low-confidence claims first; the human decides, nothing is dropped."""

    items: list[ClaimRecord]
    total: int


class AliasReviewPage(RowModel):
    items: list[AliasRecord]
    total: int


class DocumentReviewPage(RowModel):
    items: list[DocumentRecord]
    total: int


ReviewKind = Literal["claim", "alias", "document"]


class ReviewAuditCreate(RowModel):
    """One human review action, append-only (migration 0008).

    ``previous_state`` is the mutable review-relevant fields of the subject
    *before* the action, so every decision is reversible by inspection even
    though the console itself never rewrites history. ``decided_by`` is pinned
    to ``'human'``: machine verdicts live in ``er_audit`` and
    ``claims.verification_*``, never in this table.
    """

    kind: ReviewKind
    subject_id: int
    action: str
    previous_state: dict[str, Any] = Field(default_factory=dict)
    details: dict[str, Any] | None = None
    decided_by: Literal["human"] = "human"


class ReviewAuditRecord(ReviewAuditCreate):
    id: int
    created_at: datetime | None = None


RetryStage = Literal["acquire", "extract", "plan"]
RetrySubjectKind = Literal["document", "snapshot"]


@functools.lru_cache(maxsize=1)
def _plan_reason_constants() -> tuple[frozenset[str], str, str, str, str]:
    """Load the single shared planner-reason definitions lazily.

    ``fmd.plan.__init__`` imports the extract/acquire chain, which imports this
    module, so a top-level import would be circular. Importing on first use
    keeps :mod:`fmd.plan.versioning` and :mod:`fmd.plan.duplicates` the only
    definitions of these codes/stamps.
    """
    from fmd.plan.duplicates import DUPLICATE_REASON_PREFIX
    from fmd.plan.versioning import (
        PLANNER_REASON_CODES,
        STAMP_PREFIX,
        STAMP_SEPARATOR,
        UNSUPPORTED_FAMILY_PREFIX,
    )

    return (
        PLANNER_REASON_CODES,
        STAMP_PREFIX,
        STAMP_SEPARATOR,
        UNSUPPORTED_FAMILY_PREFIX,
        DUPLICATE_REASON_PREFIX,
    )


@functools.lru_cache(maxsize=1)
def _planner_shaped_reason_sql() -> str:
    """SQL predicate for reasons ``fmd.plan.versioning.is_replannable_reason`` accepts.

    Literal ``%`` is doubled because psycopg formats the whole statement, not
    only the parameters.
    """
    codes, prefix, separator, unsupported, duplicate = _plan_reason_constants()
    return (
        f"plan_reason IS NULL OR plan_reason = '' "
        f"OR plan_reason LIKE '%%{separator}{prefix}%%' "
        f"OR plan_reason LIKE '{prefix}%%' "
        "OR plan_reason IN (" + ", ".join("'" + code + "'" for code in sorted(codes)) + ") "
        f"OR plan_reason LIKE '{unsupported}%%' "
        f"OR plan_reason LIKE '{duplicate}%%'"
    )


@functools.lru_cache(maxsize=1)
def _duplicate_reason_prefix() -> str:
    return _plan_reason_constants()[4]


#: From/where shared by the ``--retry-abstained`` queue and its terminal-held
#: count: the documents a planner-shaped abstention describes, minus human
#: decisions and dead URLs. Callers append the retry-state predicate and the
#: ordering/limit, so the two queries can never disagree about the population.
def _plan_retry_selection_sql() -> str:
    return (
        "FROM documents d WHERE "
        "d.plan_state IN ('abstained', 'needs_review') "
        "AND (" + _planner_shaped_reason_sql() + ") "
        "AND (d.http_status IS NULL OR d.http_status NOT IN (404, 410)) "
        "AND NOT EXISTS (SELECT 1 FROM review_audit r "
        "  WHERE r.kind = 'document' AND r.subject_id = d.id) "
    )


#: Failure reasons that are terminal regardless of the remaining attempt
#: budget: the stage's own retry/acquisition ledgers are exhausted, so no
#: later re-extraction can succeed. Transient failures (an exception, a missing
#: target) remain retryable while ``attempts < max_attempts``.
_TERMINAL_GAPFILL_FAILURE_PREFIXES = (
    "field_exhausted",
    "extract_retry_exhausted:",
    ACQUISITION_FAILED_PREFIX,
)

#: A pending human-adjudication request written by the recognition reconciler
#: into ``claims.verification_notes``. Such a claim queues for review even when
#: supported, and is never picked up for re-verification. The marker's shape is
#: owned by ``fmd.orchestrate.ingest`` (``RECONCILER``).
_RECOGNITION_REVIEW_SQL = (
    "COALESCE(verification_notes->'recognition_reconcile'->>'decision', '') = 'needs_review'"
)

#: The one definition of "still pending verification", shared by the queue
#: selector and its remaining-count so a run cannot report a different backlog
#: from the one it drained.
_PENDING_VERIFICATION_WHERE = (
    "WHERE verification_status = 'unverified' "
    "AND superseded_by IS NULL AND retired_at IS NULL "
    f"AND NOT ({_RECOGNITION_REVIEW_SQL})"
)


class RetryStateRecord(RowModel):
    """One bounded retry ledger row (migrations 0015, 0025).

    ``attempts`` counts failures already recorded, ``next_retry_at`` is the
    exponential-backoff gate the queue honours and ``max_attempts`` is the
    bound: at or above it the subject is no longer retried (and a document is
    parked for review by its stage). A missing row means "no failure recorded",
    never "zero attempts" or a success.

    ``terminal`` marks a settled verdict: the row stays as the durable record
    of a decision that re-reading cannot change, and the retry queue excludes
    it until ``--force`` (or a human review action, which deletes the row). A
    row is settled terminal when its bound is spent (:func:`settle_at_bound`)
    as well as on a content verdict: a spent row that stayed non-terminal
    would lie about remaining work to every queue and drain probe.
    """

    subject_kind: RetrySubjectKind
    subject_id: int
    stage: RetryStage
    attempts: int
    max_attempts: int
    next_retry_at: datetime
    last_reason: str | None = None
    last_attempt_at: datetime | None = None
    updated_at: datetime | None = None
    terminal: bool = False


class IngestMarkCreate(RowModel):
    """One completed inventory ingest, keyed on (document, extractor).

    ``extractor_version`` and ``snapshot_sha256`` are the invalidation key: a
    new parser version or new snapshot bytes makes the marker stale, so the
    document is ingested again. Written only after the whole document was
    ingested (migration 0024).
    """

    document_id: int
    extractor: str
    extractor_version: str
    snapshot_sha256: str


class IngestMarkRecord(IngestMarkCreate):
    ingested_at: datetime | None = None


class ProgrammeCreate(RowModel):
    institution_id: int
    name: str
    credential_level: Literal[
        "degree", "diploma", "lateral_entry", "certificate", "postgraduate", "unknown"
    ]
    duration_months: int | None = None
    internship_months: float | None = None
    affiliated_university_id: int | None = None
    recognition_status: Literal["recognised", "conditional", "unrecognised", "unknown"] = "unknown"
    seats: int | None = None
    medium: str | None = None
    #: ER-normalised grouping key; the repo derives a stable fallback when a
    #: caller predates migration 0006.
    normalised_name: str | None = None
    #: Published attribute -> claim id that proves it (migration 0006).
    field_sources: dict[str, str] = {}
    needs_review: bool = False
    review_reasons: list[str] = []
    #: Predicate family that supplied the programme name (curriculum/seats/…).
    source_family: str | None = None
    #: Three-tier scoping outcome (migration 0010). Out-of-scope rows are kept
    #: for audit but excluded from scoring/ranking/shortlist; `uncertain` rows
    #: are out of scope AND needs_review until a human decides.
    in_scope: bool = True
    scope_reason: str | None = None
    scope_tier: Literal["rule", "semantic", "manual"] | None = None
    scope_evidence: list[str] = []
    scope_model: str | None = None
    scope_prompt_version: str | None = None
    scope_cached: bool = False
    scope_decided_at: datetime | None = None


class ProgrammeRecord(ProgrammeCreate):
    id: int
    created_at: datetime | None = None


class ProgrammeFilter(RowModel):
    credential_level: str | None = None
    recognition_status: str | None = None
    institution_id: int | None = None
    state: str | None = None
    query: str | None = None
    #: None = no scoping filter (all rows); True = in-scope only; False = the
    #: out-of-scope audit set (excluded rows, including `uncertain`).
    in_scope: bool | None = None
    #: None = no review filter; False = only rows a human may still need to
    #: clear (the score queue), True = the review queue itself.
    needs_review: bool | None = None
    #: Keyset cursor: only rows whose id is greater than this. Stable under
    #: concurrent inserts and far cheaper than a deep OFFSET.
    after_id: int | None = None
    #: Offer entities without any score row before entities already scored,
    #: so a bounded consumer never re-reads the same head while an unscored
    #: tail waits.
    unscored_first: bool = False
    limit: int = 50
    offset: int = 0


class ProgrammeFieldEvidence(RowModel):
    """One ``field_sources`` entry joined to the claim that proves it.

    ``predicate`` is the ``field_sources`` key (the predicate that produced the
    attribute); the remaining columns come from the claim and its provenance
    chain, so ``fmd programmes inspect`` can show field, claim id, quote and
    page without a second query. A claim that no longer resolves (append-only
    claims should never vanish) yields NULLs rather than an error.
    """

    predicate: str
    claim_id: int
    value: Any = None
    unit: str | None = None
    quote: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    confidence: float | None = None
    verification_status: str | None = None
    page_range: str | None = None
    url: str | None = None
    fetched_at: datetime | None = None
    sha256: str | None = None


class ProgrammeScopeDecisionCreate(RowModel):
    """One durable scoping decision (classifier cache + manual learning loop).

    ``cache_key`` is the sha256 over (normalised name, institution type,
    definition version, prompt version): one model call per new *name*, not
    per row. Human decisions use the same key space with ``decided_by='human'``
    and ``tier='manual'`` so Tier 1 consumes them before any classifier call.
    ``attempts`` is the model-call ordinal for the name (across cache-key
    versions); a name at ``classifier.max_attempts`` is parked terminally.
    """

    cache_key: str
    normalised_name: str
    raw_name: str | None = None
    institution_type: str | None = None
    country: str | None = None
    decision: Literal["in_scope", "out_of_scope", "uncertain"]
    tier: Literal["rule", "semantic", "manual"]
    confidence: float | None = None
    rationale: str | None = None
    evidence: list[str] = []
    model: str | None = None
    prompt_version: str | None = None
    cached: bool = False
    needs_review: bool = False
    flags: list[str] = []
    definition_version: str
    decided_by: Literal["classifier", "human"] = "classifier"
    attempts: int = 1
    note: str | None = None


class ProgrammeScopeDecision(ProgrammeScopeDecisionCreate):
    id: int
    created_at: datetime | None = None


class ScoreCreate(RowModel):
    entity_id: int
    scorer_version: str
    weights_version: str
    claims_hash: str
    sub_scores: dict[str, Any]
    evidence_tier: Literal["well_evidenced", "partial", "thin", "insufficient"]
    composite: float | None = None
    composite_lo: float | None = None
    composite_hi: float | None = None
    computed_at: datetime | None = None
    #: Full ``ScoreResult.as_dict()`` payload (migration 0034,
    #: ``scores.result_json``). ``None`` only for rows written before the
    #: column existed; new scores always carry it so no result field is
    #: silently dropped at persistence.
    result: dict[str, Any] | None = None


class ScoreRecord(ScoreCreate):
    id: int
    # Derived, not a column: a merge records the score ids it invalidated in
    # ``er_audit.features_json``; the row survives but must not be trusted.
    stale: bool = False


class ExamSeed(RowModel):
    id: str
    name: str
    country: str
    scope: Literal["national", "state", "institution"]
    provider: str
    registration_opens: datetime | None = None
    registration_closes: datetime | None = None
    earliest_sitting: date | None = None
    latest_sitting: date | None = None
    requires_travel: bool = True
    remote_options: bool = False
    fee_amount: Decimal | None = None
    currency: str | None = None
    source_claim_id: int | None = None


class ExamRecord(ExamSeed):
    pass


class ExamWindowCreate(RowModel):
    exam_id: str
    cycle_year: int
    registration_opens: datetime | None = None
    registration_closes: datetime | None = None
    sitting_dates: list[Any] | None = None
    source_claim_id: int | None = None
    observed_at: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def _map_sitting_dates_column(cls, data: Any) -> Any:
        # The row column is ``sitting_dates_json``; without this mapping the
        # jsonb sitting dates were silently dropped by ``extra="ignore"``.
        if isinstance(data, dict) and "sitting_dates" not in data and "sitting_dates_json" in data:
            data = {**data, "sitting_dates": data["sitting_dates_json"]}
        return data


class ExamWindowRecord(ExamWindowCreate):
    id: int


class CostItemCreate(RowModel):
    programme_id: int | None = None
    entity_id: int | None = None
    category: Literal[
        "tuition",
        "hostel",
        "mess",
        "rent",
        "utilities",
        "food",
        "food_topup",
        "transport",
        "equipment",
        "exam_fee",
        "visa",
        "insurance",
        "misc",
    ]
    label: str
    amount: Decimal
    currency: str
    period: Literal["one_time", "per_year", "per_month"]
    basis: str | None = None
    source_claim_id: int | None = None
    confidence: float | None = None
    #: Provenance method the row was materialised with (migration 0037).
    #: None on rows written before the column existed; readers report the
    #: source claim's method or "unknown", never an invented "extracted".
    method: str | None = None

    @model_validator(mode="after")
    def _one_scope(self) -> CostItemCreate:
        """Exactly one scope: a programme, or the institution entity."""
        if (self.programme_id is None) == (self.entity_id is None):
            raise ValueError("exactly one of programme_id / entity_id is required")
        return self


class CostItemRecord(CostItemCreate):
    id: int


class FinancingOptionCreate(RowModel):
    scope: Literal["domestic", "overseas"]
    lender: str
    scheme: str
    rate_min: Decimal | None = None
    rate_max: Decimal | None = None
    collateral_rules: str | None = None
    max_amount: Decimal | None = None
    moratorium_months: int | None = None
    tenure_months: int | None = None
    subsidy_rules: str | None = None
    source_claim_id: int | None = None
    observed_at: datetime | None = None


class FinancingOptionRecord(FinancingOptionCreate):
    id: int


class LLMCallLog(RowModel):
    purpose: str
    prompt_sha256: str
    prompt_path: str | None
    model: str
    provider: str
    params: dict[str, Any] | None = None
    raw_response: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    latency_ms: int | None = None
    cost_usd: float = 0.0
    cache_hit: bool = False


class LLMCallRecord(LLMCallLog):
    id: int
    created_at: datetime | None = None


class PipelineRunCreate(RowModel):
    """One stage execution in the SQL run ledger (migration 0003)."""

    run_id: str
    stage: Literal[
        "crawl",
        "acquire",
        "extract",
        "verify",
        "score",
        "programmes",
        "coverage",
        "golden",
        "failures",
        "metrics",
        "worker",
        "ingest",
        "extract_batched",
        "gapfill",
    ]
    started_at: datetime
    finished_at: datetime | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    status: Literal["running", "succeeded", "failed", "dry_run"] = "running"


class PipelineRunRecord(PipelineRunCreate):
    pass


class PipelineRunQualityCreate(RowModel):
    """One run's logs-manager quality-stats row (migration 0014).

    ``stats`` is the full report; ``insights`` and ``incidents`` are the
    phase-1 crawl insights and the incident-artifact index, mirrored as
    separate JSONB columns so a SQL client can query them without the run dir.
    """

    run_id: str
    schema_version: int = 1
    stats: dict[str, Any] = Field(default_factory=dict)
    insights: list[dict[str, Any]] = Field(default_factory=list)
    incidents: list[dict[str, Any]] = Field(default_factory=list)


class PipelineRunQualityRecord(PipelineRunQualityCreate):
    computed_at: datetime | None = None


class FrontierUpsert(RowModel):
    url: str
    domain: str
    priority: int = 0
    next_allowed_at: datetime | None = None
    state: Literal["queued", "in_progress", "done", "failed", "quarantined"] = "queued"
    http_method: Literal["GET", "POST"] = "GET"
    http_body: dict[str, Any] | None = None
    request_headers: dict[str, Any] | None = None
    source_id: str | None = None
    extraction_family: str | None = None
    entity_id: int | None = None
    #: Role discovery declared for this ref (migration 0017). NULL keeps the
    #: content-based classification in fmd.plan.roles.
    document_role: str | None = None

    @classmethod
    def from_document_ref(cls, ref: Any, **fields: Any) -> FrontierUpsert:
        """Enqueue a ``DocumentRef`` without losing its request shape.

        ``http_method`` / ``http_body`` / ``request_headers`` persist in
        ``crawl_frontier`` so a queued ``admin-ajax`` POST page is still
        replayable after a restart. Conditional validators (``etag`` /
        ``last_modified``) become ``If-None-Match`` / ``If-Modified-Since``
        request headers: the frontier has no validator columns, and this is the
        form the next fetch needs anyway.
        """
        metadata = getattr(ref, "metadata", None) or {}
        method = str(metadata.get("request_method") or metadata.get("http_method") or "GET").upper()
        if method not in {"GET", "POST"}:
            raise ValueError(f"unsupported request method {method!r} (GET or POST)")
        body = metadata.get("request_body", metadata.get("http_body"))
        raw_headers = metadata.get("request_headers") or metadata.get("headers")
        headers = dict(raw_headers) if isinstance(raw_headers, dict) else {}
        etag = getattr(ref, "etag", None) or metadata.get("etag")
        last_modified = getattr(ref, "last_modified", None) or metadata.get("last_modified")
        lowered = {key.lower() for key in headers}
        if etag and "if-none-match" not in lowered:
            headers["If-None-Match"] = str(etag)
        if last_modified and "if-modified-since" not in lowered:
            headers["If-Modified-Since"] = str(last_modified)
        from urllib.parse import urlsplit

        # Discovery may already know the target; carry it as a column, never as
        # a synthetic request header. The planner refines it after the fetch.
        family = metadata.get("family") or metadata.get("document_family")
        if family and "extraction_family" not in fields:
            fields["extraction_family"] = str(family)
        if metadata.get("entity_id") is not None and "entity_id" not in fields:
            with contextlib.suppress(TypeError, ValueError):
                fields["entity_id"] = int(metadata["entity_id"])
        role = metadata.get("document_role")
        if role and "document_role" not in fields:
            fields["document_role"] = str(role)

        return cls(
            url=ref.url,
            domain=fields.pop("domain", None) or (urlsplit(ref.url).hostname or ""),
            priority=fields.pop("priority", getattr(ref, "priority", 0) or 0),
            http_method=method,
            http_body=body if isinstance(body, dict) else None,
            request_headers=headers or None,
            source_id=fields.pop("source_id", None) or getattr(ref, "source_id", None),
            **fields,
        )


class FrontierRecord(FrontierUpsert):
    attempts: int = 0
    tier_used: str | None = None
    ban_score: float | None = None
    yield_score: float | None = None
    #: Set when a 404/410 expired this row (with ``next_allowed_at`` as the
    #: re-check stamp) and cleared when it is revived (migration 0018).
    expired_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True)
class DomainCensus:
    """One registrable domain's due frontier work (domain-selection input).

    ``due`` is the count of ``queued`` rows with ``next_allowed_at <= at``,
    ``max_priority``/``sum_priority`` are the evidence-richness signals over
    those rows, and ``source_ids`` are the distinct sources that own them (for
    deterministic source-priority ranking). Shared by the Postgres and
    in-memory frontier repos so domain census and selection have parity.
    """

    domain: str
    due: int
    max_priority: int
    sum_priority: int
    source_ids: tuple[str, ...] = ()


class CrawlEnumerationUpsert(RowModel):
    """One resumable enumeration cursor (migration 0023).

    ``cursor`` is adapter-owned JSON: the crawler stores and returns it
    verbatim, so the shape of a BFS checkpoint is never a database contract.
    """

    source_id: str
    seed_url: str
    state: Literal["pending", "in_progress", "done"] = "pending"
    pages_read: int = 0
    cursor: dict[str, Any] = Field(default_factory=dict)


class CrawlEnumerationRecord(CrawlEnumerationUpsert):
    updated_at: datetime | None = None


class DomainPolitenessRecord(RowModel):
    domain: str
    rps: float | None = None
    crawl_delay: float | None = None
    robots: dict[str, Any] | None = None
    robots_fetched_at: datetime | None = None
    quarantined_until: datetime | None = None


class DocumentParsePut(RowModel):
    """One parse-cache lookup row (migration 0011).

    ``key_digest`` is the caller-computed cache key (sha256 over snapshot sha,
    tier, policy digest and payload schema version); the components are stored
    beside it so a row is auditable without recomputing the key.
    """

    key_digest: str
    snapshot_sha256: str
    tier: str
    policy_digest: str
    schema_version: int
    object_sha256: str
    pages: int
    parser: str
    parser_version: str | None = None


class DocumentParseRecord(DocumentParsePut):
    created_at: datetime | None = None


# --------------------------------------------------------------------------- repos


class CountriesRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def upsert(self, seed: CountrySeed) -> CountryRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO countries
                    (code, name, enabled, currency, tier, languages_json, capabilities_json,
                     updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, now())
                ON CONFLICT (code) DO UPDATE SET
                    name = EXCLUDED.name,
                    enabled = EXCLUDED.enabled,
                    currency = EXCLUDED.currency,
                    tier = EXCLUDED.tier,
                    languages_json = EXCLUDED.languages_json,
                    capabilities_json = EXCLUDED.capabilities_json,
                    updated_at = now()
                RETURNING *
                """,
                (
                    seed.code,
                    seed.name,
                    seed.enabled,
                    seed.currency,
                    seed.tier,
                    _json(seed.languages),
                    _json(seed.capabilities),
                ),
            ).fetchone()
        assert row is not None
        return _country(row)

    def get(self, code: str) -> CountryRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM countries WHERE code = %s", (code,)).fetchone()
        return _country(row) if row else None

    def list(self, enabled_only: bool = False) -> list[CountryRecord]:
        sql = "SELECT * FROM countries"
        if enabled_only:
            sql += " WHERE enabled"
        sql += " ORDER BY code"
        with self.db.connection() as conn:
            rows = conn.execute(sql).fetchall()
        return [_country(row) for row in rows]


class SourcesRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def upsert(self, seed: SourceSeed) -> SourceRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO sources
                    (id, name, base_url, kind, format, cadence_days, trust, adapter, enabled,
                     notes, requires_manual_review, seeds_json, config_json, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    base_url = EXCLUDED.base_url,
                    kind = EXCLUDED.kind,
                    format = EXCLUDED.format,
                    cadence_days = EXCLUDED.cadence_days,
                    trust = EXCLUDED.trust,
                    adapter = EXCLUDED.adapter,
                    enabled = EXCLUDED.enabled,
                    notes = EXCLUDED.notes,
                    requires_manual_review = EXCLUDED.requires_manual_review,
                    seeds_json = EXCLUDED.seeds_json,
                    config_json = EXCLUDED.config_json,
                    updated_at = now()
                RETURNING *
                """,
                (
                    seed.id,
                    seed.name,
                    seed.base_url,
                    seed.kind,
                    seed.format,
                    seed.cadence_days,
                    seed.trust,
                    seed.adapter,
                    seed.enabled,
                    seed.notes,
                    seed.requires_manual_review,
                    _json(seed.seeds),
                    _json(seed.config),
                ),
            ).fetchone()
        assert row is not None
        return _source(row)

    def get(self, source_id: str) -> SourceRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM sources WHERE id = %s", (source_id,)).fetchone()
        return _source(row) if row else None

    def list(self) -> list[SourceRecord]:
        with self.db.connection() as conn:
            rows = conn.execute("SELECT * FROM sources ORDER BY id").fetchall()
        return [_source(row) for row in rows]


class AppendOnlyViolation(RuntimeError):
    """An append-only registry was asked to change an existing row.

    Corrections are appended under a NEW id (``<id>@<date-of-correction>``);
    rewriting history is the one thing a trust surface must never do.
    """


class SourceExclusionsRepo:
    """The source-exclusion registry (PLAN v1-w9c): append-only.

    ``append`` inserts a new exclusion, or accepts an identical re-seed as a
    no-op. An attempt to CHANGE an existing row's name or reason raises
    :class:`AppendOnlyViolation` — the correction must be appended under a new
    id so the registry keeps its history.
    """

    def __init__(self, database: Database) -> None:
        self.db = database

    def append(self, seed: SourceExclusionSeed) -> str:
        """Append one exclusion; returns ``"appended"`` or ``"unchanged"``."""
        with self.db.connection() as conn:
            inserted = conn.execute(
                """
                INSERT INTO source_exclusions (id, name, reason, updated_at)
                VALUES (%s, %s, %s, now())
                ON CONFLICT (id) DO NOTHING
                RETURNING id
                """,
                (seed.id, seed.name, seed.reason),
            ).fetchone()
            if inserted is not None:
                return "appended"
            row = conn.execute(
                "SELECT name, reason FROM source_exclusions WHERE id = %s", (seed.id,)
            ).fetchone()
        if row is None:  # pragma: no cover - conflict without a row is impossible
            raise AppendOnlyViolation(f"source exclusion {seed.id!r} conflicted but is missing")
        if row["name"] != seed.name or row["reason"] != seed.reason:
            raise AppendOnlyViolation(
                f"source exclusion {seed.id!r} already exists with a different "
                f"name/reason; append a correction under a new id "
                f"(for example {seed.id}@<date>) instead of rewriting it"
            )
        return "unchanged"


class EntitiesRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def create(self, create: EntityCreate) -> EntityRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO entities
                    (kind, canonical_name, country, state, city, status, normalised_name,
                     blocking_key, website_url, institution_type, aishe_code)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    create.kind,
                    create.canonical_name,
                    create.country,
                    create.state,
                    create.city,
                    create.status,
                    create.normalised_name,
                    create.blocking_key,
                    create.website_url,
                    create.institution_type,
                    create.aishe_code,
                ),
            ).fetchone()
        assert row is not None
        return _entity(row)

    def get(self, entity_id: int) -> EntityRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM entities WHERE id = %s", (entity_id,)).fetchone()
        return _entity(row) if row else None

    def find(self, kind: str, canonical_name: str) -> EntityRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM entities WHERE kind = %s AND canonical_name = %s "
                "ORDER BY id LIMIT 1",
                (kind, canonical_name),
            ).fetchone()
        return _entity(row) if row else None

    def find_normalised(self, kind: str, normalised_name: str) -> EntityRecord | None:
        """Idempotent inventory match on the ER-normalised name (migration 0002)."""
        if not normalised_name:
            return None
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM entities WHERE kind = %s AND normalised_name = %s "
                "ORDER BY id LIMIT 1",
                (kind, normalised_name),
            ).fetchone()
        return _entity(row) if row else None

    def find_by_aishe_code(self, aishe_code: str) -> list[int]:
        """Every entity id whose AISHE code is exactly this code (migration 0016).

        Both sides are normalised (case, separators, surrounding whitespace)
        before comparison; a stored string holding two codes, a different
        number or a different prefix never matches. The result is a list, not a
        single row: ``entities.aishe_code`` is deliberately not unique, so two
        entity rows can carry the same printed code until ER merges them, and
        the caller must treat more than one candidate as ambiguous instead of
        picking one. A merged row resolves to its survivor.
        """
        key = compact_aishe_code(aishe_code)
        if key is None:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT COALESCE(merged_into_entity_id, id) AS entity_id
                FROM entities
                WHERE aishe_code IS NOT NULL
                  AND upper(regexp_replace(aishe_code, '[^A-Za-z0-9]', '', 'g')) = %s
                ORDER BY entity_id
                """,
                (key,),
            ).fetchall()
        return [int(row["entity_id"]) for row in rows]

    def update_details(
        self,
        entity_id: int,
        *,
        state: str | None = None,
        city: str | None = None,
        institution_type: str | None = None,
        website_url: str | None = None,
        normalised_name: str | None = None,
        blocking_key: str | None = None,
        aishe_code: str | None = None,
    ) -> EntityRecord | None:
        """Fill inventory facts without clearing what a human/source already set.

        A supplied value wins (an inventory refresh is newer than the stored
        row); an omitted value is left untouched. Never deletes evidence.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE entities SET
                    state = COALESCE(%s, state),
                    city = COALESCE(%s, city),
                    institution_type = COALESCE(%s, institution_type),
                    website_url = COALESCE(%s, website_url),
                    normalised_name = COALESCE(normalised_name, %s),
                    blocking_key = COALESCE(blocking_key, %s),
                    aishe_code = COALESCE(aishe_code, %s)
                WHERE id = %s
                RETURNING *
                """,
                (
                    state,
                    city,
                    institution_type,
                    website_url,
                    normalised_name,
                    blocking_key,
                    aishe_code,
                    entity_id,
                ),
            ).fetchone()
        return _entity(row) if row else None

    def reclassify_kind_from_provenance(
        self,
        *,
        clinical_source_ids: list[str],
        institution_source_ids: list[str],
        from_kind: str = "institution",
        to_kind: str = "hospital",
    ) -> dict[str, int]:
        """Repair ``kind`` for rows created before a source-kind mapping existed.

        The only inputs are provenance rows the ingest stage itself recorded
        when the entity was created or matched: ``entity_aliases.source_id``,
        ``institution_domains.discovered_by`` and the source of the document
        behind each claim (claim -> extraction -> snapshot -> document). An
        ``institution`` row is reclassified to ``to_kind`` only when it is bound
        to a clinical source *and* bound to no institution-inventory source: a
        name that merely looks like a hospital is never evidence. Rows bound to
        both are left untouched and counted ``skipped_conflicted`` (a teaching
        hospital can be listed by both a clinical directory and an institution
        inventory); rows whose normalised name already belongs to a ``to_kind``
        entity are counted ``skipped_duplicate`` instead of creating a second
        row in the new namespace. Rows with no clinical provenance row at all
        are simply not candidates: UNKNOWN stays untouched, never guessed.

        Idempotent: a reclassified row is no longer ``from_kind``, so a second
        pass finds no candidates. Alias rows are not deleted or relabelled --
        the institution alias/ER universes are kind-scoped, so the kind change
        alone removes the entity (and its aliases) from institution resolution.
        """
        result = {"reclassified": 0, "skipped_conflicted": 0, "skipped_duplicate": 0}
        clinical = [str(source_id) for source_id in clinical_source_ids]
        if not clinical:
            return result
        institution = [str(source_id) for source_id in institution_source_ids]
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                WITH provenance AS (
                    SELECT entity_id, source_id FROM entity_aliases
                    WHERE source_id IS NOT NULL
                    UNION ALL
                    SELECT entity_id, discovered_by AS source_id
                    FROM institution_domains
                    WHERE entity_id IS NOT NULL AND discovered_by IS NOT NULL
                    UNION ALL
                    SELECT c.entity_id, d.source_id
                    FROM claims c
                    JOIN extractions ex ON ex.id = c.extraction_id
                    JOIN snapshots s ON s.id = ex.snapshot_id
                    JOIN documents d ON d.id = s.document_id
                    WHERE d.source_id IS NOT NULL
                ), clinical_bound AS (
                    SELECT DISTINCT entity_id FROM provenance
                    WHERE source_id = ANY(%s::text[])
                )
                SELECT e.id AS entity_id,
                    EXISTS (
                        SELECT 1 FROM provenance p
                        WHERE p.entity_id = e.id AND p.source_id = ANY(%s::text[])
                    ) AS institution_bound,
                    EXISTS (
                        SELECT 1 FROM entities h
                        WHERE h.kind = %s AND h.id <> e.id
                          AND h.normalised_name IS NOT NULL
                          AND h.normalised_name = e.normalised_name
                    ) AS duplicate_bound
                FROM entities e
                JOIN clinical_bound cb ON cb.entity_id = e.id
                WHERE e.kind = %s AND e.merged_into_entity_id IS NULL
                ORDER BY e.id
                """,
                (clinical, institution, to_kind, from_kind),
            ).fetchall()
            eligible: list[int] = []
            for row in rows:
                if row["institution_bound"]:
                    result["skipped_conflicted"] += 1
                elif row["duplicate_bound"]:
                    result["skipped_duplicate"] += 1
                else:
                    eligible.append(int(row["entity_id"]))
            if eligible:
                cursor = conn.execute(
                    "UPDATE entities SET kind = %s WHERE id = ANY(%s)",
                    (to_kind, eligible),
                )
                result["reclassified"] = int(cursor.rowcount or 0)
        return result

    def find_by_blocking_key(
        self, blocking_key: str, kind: str | None = None, limit: int = 50
    ) -> list[EntityRecord]:
        sql = "SELECT * FROM entities WHERE blocking_key = %s AND merged_into_entity_id IS NULL"
        params: list[Any] = [blocking_key]
        if kind is not None:
            sql += " AND kind = %s"
            params.append(kind)
        sql += " ORDER BY id LIMIT %s"
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [_entity(row) for row in rows]

    def list(
        self,
        kind: str | None = None,
        limit: int | None = 100,
        offset: int = 0,
        include_merged: bool = True,
    ) -> list[EntityRecord]:
        """Rows ordered by id; ``limit=None`` returns the whole (filtered) table.

        The candidate universe for ER must be complete, so the planner passes
        ``limit=None``: a truncated prefix silently hides every entity past the
        cut. ``limit`` stays optional for the paging callers.
        """
        conditions: list[str] = []
        params: list[Any] = []
        if kind is not None:
            conditions.append("kind = %s")
            params.append(kind)
        if not include_merged:
            conditions.append("merged_into_entity_id IS NULL")
        where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
        sql = f"SELECT * FROM entities{where} ORDER BY id"  # noqa: S608
        if limit is not None:
            sql += " LIMIT %s OFFSET %s"
            params.extend([limit, offset])
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [_entity(row) for row in rows]

    # ------------------------------------------------------------------ merge audit
    def record_audit(self, audit: ERAuditCreate) -> ERAuditRecord:
        if audit.subject_entity_id == audit.candidate_entity_id:
            raise ValueError("an entity cannot be audited against itself")
        if not 0.0 <= audit.score <= 1.0:
            raise ValueError("audit score must be in [0, 1]")
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO er_audit
                    (subject_entity_id, candidate_entity_id, band, score, features_json,
                     thresholds_version, model, model_verdict, model_reason, decided_by,
                     claims_hash)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    audit.subject_entity_id,
                    audit.candidate_entity_id,
                    audit.band,
                    audit.score,
                    _json(audit.features),
                    audit.thresholds_version,
                    audit.model,
                    audit.model_verdict,
                    audit.model_reason,
                    audit.decided_by,
                    audit.claims_hash,
                ),
            ).fetchone()
        assert row is not None
        return _er_audit(row)

    def merge(
        self,
        entity_id: int,
        into_entity_id: int,
        *,
        score: float = 1.0,
        features: dict[str, Any] | None = None,
        thresholds_version: str = "manual",
        model: str | None = None,
        model_verdict: str | None = None,
        model_reason: str | None = None,
        decided_by: Literal["auto", "model", "human"] = "human",
        claims_hash: str | None = None,
    ) -> tuple[EntityRecord, ERAuditRecord]:
        """Merge ``entity_id`` into ``into_entity_id`` and move its evidence.

        In one transaction this:

        * reparents ``claims.entity_id``, ``entity_aliases.entity_id``,
          ``programmes.institution_id`` and ``programmes.affiliated_university_id``;
        * records the exact ids it moved (plus the dependent ``cost_items`` /
          ``financing_options`` rows and the target's prior claim ids) in
          ``er_audit.features_json.evidence`` so :meth:`unmerge` can move exactly
          those rows back;
        * records the ``scores`` rows the merge invalidated in
          ``features_json.scores_invalidated`` — they are kept, never deleted.

        Claim content (value/quote/span/confidence/...) is never touched: only
        the owning entity changes.

        Reversible: :meth:`unmerge` moves the recorded evidence back and appends
        a ``reject`` audit row, so the full history is preserved.
        """
        if entity_id == into_entity_id:
            raise ValueError("cannot merge an entity into itself")
        if not 0.0 <= score <= 1.0:
            raise ValueError("merge score must be in [0, 1]")
        with self.db.connection() as conn:
            subject = conn.execute("SELECT * FROM entities WHERE id = %s", (entity_id,)).fetchone()
            target = conn.execute(
                "SELECT * FROM entities WHERE id = %s", (into_entity_id,)
            ).fetchone()
            if subject is None:
                raise ValueError(f"entity {entity_id} does not exist")
            if target is None:
                raise ValueError(f"target entity {into_entity_id} does not exist")
            if subject["merged_into_entity_id"] is not None:
                raise ValueError(f"entity {entity_id} is already merged")
            if target["merged_into_entity_id"] is not None:
                raise ValueError(
                    f"target entity {into_entity_id} is itself merged; merge into the survivor"
                )
            evidence = self._reparent_evidence(conn, entity_id, into_entity_id, operation="merge")
            invalidated = self._invalidate_scores(conn, entity_id, into_entity_id)
            row = conn.execute(
                """
                UPDATE entities
                SET merged_into_entity_id = %s, merged_at = now(), status = 'merged'
                WHERE id = %s
                RETURNING *
                """,
                (into_entity_id, entity_id),
            ).fetchone()
            payload = dict(features or {})
            payload.update(
                {
                    "operation": "merge",
                    "evidence": evidence,
                    "scores_invalidated": invalidated,
                }
            )
            audit_row = conn.execute(
                """
                INSERT INTO er_audit
                    (subject_entity_id, candidate_entity_id, band, score, features_json,
                     thresholds_version, model, model_verdict, model_reason, decided_by,
                     claims_hash)
                VALUES (%s, %s, 'accept', %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    entity_id,
                    into_entity_id,
                    score,
                    _json(payload),
                    thresholds_version,
                    model,
                    model_verdict,
                    model_reason,
                    decided_by,
                    claims_hash,
                ),
            ).fetchone()
        assert row is not None and audit_row is not None
        return _entity(row), _er_audit(audit_row)

    # ------------------------------------------------------------------ merge internals
    @staticmethod
    def _ids(rows: list[Any]) -> list[int]:
        return [int(row["id"]) for row in rows]

    @staticmethod
    def _record_attribution_events(
        conn: Any,
        claim_ids: Sequence[int],
        old_entity_id: int,
        new_entity_id: int,
        operation: Literal["merge", "unmerge"],
    ) -> None:
        """Append old/new attribution for every claim before its entity moves.

        The claims append-only trigger (migration 0038) refuses an entity_id
        change without a matching event in the same transaction, so no claim
        can be silently re-attributed.
        """
        if not claim_ids:
            return
        conn.execute(
            "INSERT INTO entity_attribution_events "
            "    (claim_id, old_entity_id, new_entity_id, operation) "
            "SELECT id, %s, %s, %s FROM claims "
            "WHERE id = ANY(%s) AND entity_id = %s ORDER BY id",
            (old_entity_id, new_entity_id, operation, list(claim_ids), old_entity_id),
        )

    def _reparent_evidence(
        self,
        conn: Any,
        source: int,
        target: int,
        *,
        operation: Literal["merge", "unmerge"] = "merge",
    ) -> dict[str, Any]:
        """Move every entity-owned row from ``source`` to ``target``.

        Returns the exact id sets that moved. Dependent rows that follow by FK
        (``cost_items`` via ``programme_id``, ``financing_options`` via
        ``source_claim_id``) are recorded so :meth:`unmerge` can verify they did
        not drift, but they need no UPDATE: their parent moved.
        """
        target_claims_before = self._ids(
            conn.execute(
                "SELECT id FROM claims WHERE entity_id = %s ORDER BY id", (target,)
            ).fetchall()
        )
        claim_ids = self._ids(
            conn.execute(
                "SELECT id FROM claims WHERE entity_id = %s ORDER BY id", (source,)
            ).fetchall()
        )
        if claim_ids:
            self._record_attribution_events(conn, claim_ids, source, target, operation)
            conn.execute("UPDATE claims SET entity_id = %s WHERE entity_id = %s", (target, source))

        # An alias already present on the target would violate the
        # (entity_id, alias, alias_type) unique index. Those rows stay on the
        # source (nothing is deleted) and are recorded explicitly.
        alias_conflicts = self._ids(
            conn.execute(
                """
                SELECT s.id
                FROM entity_aliases s
                JOIN entity_aliases t
                  ON t.entity_id = %s AND t.alias = s.alias AND t.alias_type = s.alias_type
                WHERE s.entity_id = %s
                ORDER BY s.id
                """,
                (target, source),
            ).fetchall()
        )
        all_aliases = self._ids(
            conn.execute(
                "SELECT id FROM entity_aliases WHERE entity_id = %s ORDER BY id", (source,)
            ).fetchall()
        )
        conflict_set = set(alias_conflicts)
        alias_ids = [alias_id for alias_id in all_aliases if alias_id not in conflict_set]
        if alias_ids:
            conn.execute(
                "UPDATE entity_aliases SET entity_id = %s WHERE id = ANY(%s)",
                (target, alias_ids),
            )

        programme_ids = self._ids(
            conn.execute(
                "SELECT id FROM programmes WHERE institution_id = %s ORDER BY id", (source,)
            ).fetchall()
        )
        affiliated_ids = self._ids(
            conn.execute(
                "SELECT id FROM programmes WHERE affiliated_university_id = %s ORDER BY id",
                (source,),
            ).fetchall()
        )
        if programme_ids:
            conn.execute(
                "UPDATE programmes SET institution_id = %s WHERE institution_id = %s",
                (target, source),
            )
        if affiliated_ids:
            conn.execute(
                "UPDATE programmes SET affiliated_university_id = %s "
                "WHERE affiliated_university_id = %s",
                (target, source),
            )

        cost_item_ids = (
            self._ids(
                conn.execute(
                    "SELECT id FROM cost_items WHERE programme_id = ANY(%s) ORDER BY id",
                    (programme_ids,),
                ).fetchall()
            )
            if programme_ids
            else []
        )
        financing_ids = (
            self._ids(
                conn.execute(
                    "SELECT id FROM financing_options WHERE source_claim_id = ANY(%s) ORDER BY id",
                    (claim_ids,),
                ).fetchall()
            )
            if claim_ids
            else []
        )
        return {
            "claims": claim_ids,
            "aliases": alias_ids,
            "aliases_left_on_source": alias_conflicts,
            "programmes": programme_ids,
            "affiliated_programmes": affiliated_ids,
            "cost_items": cost_item_ids,
            "financing_options": financing_ids,
            "target_claims_before": target_claims_before,
        }

    @staticmethod
    def _invalidate_scores(conn: Any, source: int, target: int) -> dict[str, list[int]]:
        """Record (never delete) the score rows a membership change invalidates."""
        invalidated: dict[str, list[int]] = {}
        for key, entity_id in (("source", source), ("target", target)):
            invalidated[key] = [
                int(row["id"])
                for row in conn.execute(
                    "SELECT id FROM scores WHERE entity_id = %s ORDER BY id", (entity_id,)
                ).fetchall()
            ]
        return invalidated

    def _unmerge_drift(
        self, conn: Any, source: int, target: int, evidence: dict[str, Any]
    ) -> list[str]:
        """Every way the current evidence no longer matches what the merge moved."""
        moved = evidence.get("evidence", evidence)
        target_claims_before = evidence.get(
            "target_claims_before", moved.get("target_claims_before") or []
        )
        drift: list[str] = []

        claim_ids = [int(value) for value in moved.get("claims") or []]
        expected = {*(int(value) for value in target_claims_before), *claim_ids}
        current_target_claims = {
            int(row["id"])
            for row in conn.execute(
                "SELECT id FROM claims WHERE entity_id = %s", (target,)
            ).fetchall()
        }
        new_claims = sorted(current_target_claims - expected)
        if new_claims:
            drift.append(
                f"claims attached to the survivor (entity {target}) after the merge: {new_claims}"
            )
        missing_claims = sorted(set(claim_ids) - current_target_claims)
        if missing_claims:
            drift.append(
                f"claims moved by the merge are no longer owned by entity {target}: "
                f"{missing_claims}"
            )

        alias_ids = [int(value) for value in moved.get("aliases") or []]
        current_target_aliases = {
            int(row["id"])
            for row in conn.execute(
                "SELECT id FROM entity_aliases WHERE entity_id = %s", (target,)
            ).fetchall()
        }
        missing_aliases = sorted(set(alias_ids) - current_target_aliases)
        if missing_aliases:
            drift.append(
                f"aliases moved by the merge are no longer owned by entity {target}: "
                f"{missing_aliases}"
            )

        programme_ids = [int(value) for value in moved.get("programmes") or []]
        affiliated_ids = [int(value) for value in moved.get("affiliated_programmes") or []]
        programme_ownership = {
            int(row["id"]): (row["institution_id"], row["affiliated_university_id"])
            for row in conn.execute(
                "SELECT id, institution_id, affiliated_university_id FROM programmes "
                "WHERE id = ANY(%s)",
                (programme_ids + affiliated_ids,),
            ).fetchall()
        }
        for programme_id in programme_ids:
            ownership = programme_ownership.get(programme_id)
            if ownership is None or ownership[0] != target:
                drift.append(f"programme {programme_id} is no longer owned by entity {target}")
        for programme_id in affiliated_ids:
            ownership = programme_ownership.get(programme_id)
            if ownership is None or ownership[1] != target:
                drift.append(
                    f"programme {programme_id} is no longer affiliated with entity {target}"
                )

        # cost_items / financing_options follow their parent; a changed parent
        # means the evidence set is no longer the one the merge captured.
        for row in conn.execute(
            "SELECT id, programme_id FROM cost_items WHERE id = ANY(%s)",
            ([int(value) for value in moved.get("cost_items") or []],),
        ).fetchall():
            if int(row["programme_id"]) not in {
                int(value) for value in moved.get("programmes") or []
            }:
                drift.append(f"cost item {row['id']} no longer belongs to a moved programme")
        for row in conn.execute(
            "SELECT id, source_claim_id FROM financing_options WHERE id = ANY(%s)",
            ([int(value) for value in moved.get("financing_options") or []],),
        ).fetchall():
            if row["source_claim_id"] not in set(claim_ids):
                drift.append(f"financing option {row['id']} no longer cites a moved claim")
        return drift

    def unmerge(
        self, entity_id: int, *, decided_by: Literal["auto", "human"] = "human"
    ) -> UnmergeResult:
        """Move the merge's evidence back and append a ``reject`` audit row.

        This is a true inverse of :meth:`merge`: only the row ids recorded in the
        merge audit move back, and nothing moves if the evidence has drifted
        (e.g. new claims arrived on the survivor). A conflict is returned with a
        ``drift`` list instead of being applied silently.
        """
        with self.db.connection() as conn:
            subject = conn.execute("SELECT * FROM entities WHERE id = %s", (entity_id,)).fetchone()
            if subject is None:
                raise ValueError(f"entity {entity_id} does not exist")
            previous = subject["merged_into_entity_id"]
            if previous is None:
                raise ValueError(f"entity {entity_id} is not merged")
            previous = int(previous)
            merge_audit = conn.execute(
                """
                SELECT * FROM er_audit
                WHERE subject_entity_id = %s AND candidate_entity_id = %s
                  AND band = 'accept'
                  AND features_json->>'operation' = 'merge'
                ORDER BY id DESC LIMIT 1
                """,
                (entity_id, previous),
            ).fetchone()
            if merge_audit is None:
                raise ValueError(
                    f"entity {entity_id} has no merge audit row recording moved evidence; "
                    "refusing to guess what to move back"
                )
            evidence = (merge_audit["features_json"] or {}).get("evidence")
            if not evidence:
                raise ValueError(
                    f"merge audit for entity {entity_id} does not record the moved evidence; "
                    "refusing to guess what to move back"
                )

            drift = self._unmerge_drift(conn, entity_id, previous, evidence)
            if drift:
                return UnmergeResult(entity=_entity(subject), conflict=True, drift=tuple(drift))

            moved = evidence.get("evidence", evidence)
            moved_back: dict[str, list[int]] = {}
            for key in ("claims", "aliases"):
                ids = [int(value) for value in moved.get(key) or []]
                if ids:
                    if key == "claims":
                        self._record_attribution_events(conn, ids, previous, entity_id, "unmerge")
                    table = "claims" if key == "claims" else "entity_aliases"
                    column = "entity_id"
                    cursor = conn.execute(
                        f"UPDATE {table} SET {column} = %s WHERE id = ANY(%s) "  # noqa: S608
                        f"AND {column} = %s",
                        (entity_id, ids, previous),
                    )
                    if cursor.rowcount != len(ids):
                        raise ValueError(
                            f"unmerge of entity {entity_id} moved {cursor.rowcount} of "
                            f"{len(ids)} {key}; refusing a partial revert"
                        )
                    moved_back[key] = ids
            programme_ids = [int(value) for value in moved.get("programmes") or []]
            if programme_ids:
                cursor = conn.execute(
                    "UPDATE programmes SET institution_id = %s WHERE id = ANY(%s) "
                    "AND institution_id = %s",
                    (entity_id, programme_ids, previous),
                )
                if cursor.rowcount != len(programme_ids):
                    raise ValueError(
                        f"unmerge of entity {entity_id} moved {cursor.rowcount} of "
                        f"{len(programme_ids)} programmes; refusing a partial revert"
                    )
                moved_back["programmes"] = programme_ids
            affiliated_ids = [int(value) for value in moved.get("affiliated_programmes") or []]
            if affiliated_ids:
                cursor = conn.execute(
                    "UPDATE programmes SET affiliated_university_id = %s WHERE id = ANY(%s) "
                    "AND affiliated_university_id = %s",
                    (entity_id, affiliated_ids, previous),
                )
                if cursor.rowcount != len(affiliated_ids):
                    raise ValueError(
                        f"unmerge of entity {entity_id} reverted {cursor.rowcount} of "
                        f"{len(affiliated_ids)} affiliations; refusing a partial revert"
                    )
                moved_back["affiliated_programmes"] = affiliated_ids

            invalidated = self._invalidate_scores(conn, entity_id, previous)
            row = conn.execute(
                """
                UPDATE entities
                SET merged_into_entity_id = NULL, merged_at = NULL, status = 'active'
                WHERE id = %s
                RETURNING *
                """,
                (entity_id,),
            ).fetchone()
            payload = {
                "operation": "unmerge",
                "merged_into": previous,
                "moved_back": moved_back,
                "scores_invalidated": invalidated,
            }
            audit_row = conn.execute(
                """
                INSERT INTO er_audit
                    (subject_entity_id, candidate_entity_id, band, score, features_json,
                     thresholds_version, decided_by)
                VALUES (%s, %s, 'reject', 0.0, %s, 'manual', %s)
                RETURNING *
                """,
                (entity_id, previous, _json(payload), decided_by),
            ).fetchone()
        assert row is not None and audit_row is not None
        return UnmergeResult(entity=_entity(row), audit=_er_audit(audit_row), moved_back=moved_back)

    def audit_for_pair(
        self, subject_entity_id: int, candidate_entity_id: int, limit: int = 50
    ) -> list[ERAuditRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM er_audit WHERE subject_entity_id = %s "
                "AND candidate_entity_id = %s ORDER BY created_at DESC, id DESC LIMIT %s",
                (subject_entity_id, candidate_entity_id, limit),
            ).fetchall()
        return [_er_audit(row) for row in rows]

    def audit_recent(self, limit: int = 50, since: datetime | None = None) -> list[ERAuditRecord]:
        if since is None:
            sql = "SELECT * FROM er_audit ORDER BY created_at DESC, id DESC LIMIT %s"
            params: tuple[Any, ...] = (limit,)
        else:
            sql = (
                "SELECT * FROM er_audit WHERE created_at >= %s "
                "ORDER BY created_at DESC, id DESC LIMIT %s"
            )
            params = (since, limit)
        with self.db.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_er_audit(row) for row in rows]


class AliasesRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def create(self, create: AliasCreate) -> AliasRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO entity_aliases
                    (entity_id, alias, alias_type, source_id, confidence, span_start,
                     span_end, quote, source_document_id, source_extraction_id,
                     confirmed_by, confirmed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    create.entity_id,
                    create.alias,
                    create.alias_type,
                    create.source_id,
                    create.confidence,
                    create.span_start,
                    create.span_end,
                    create.quote,
                    create.source_document_id,
                    create.source_extraction_id,
                    create.confirmed_by,
                    create.confirmed_at,
                ),
            ).fetchone()
        assert row is not None
        return AliasRecord.model_validate(row)

    def list_for_entity(self, entity_id: int) -> list[AliasRecord]:
        """Aliases that still count for resolution, oldest first.

        This is the read the ER candidate universe consumes, so an alias a
        human *rejected* (review_status, migration 0008) stops resolving
        mentions immediately: a rejected suggestion must not keep boosting
        similarity or locking a pair. Confirmed and still-pending rows stay
        visible — pending is the pre-review default, not a distrust verdict.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM entity_aliases WHERE entity_id = %s "
                "AND review_status <> 'rejected' ORDER BY id",
                (entity_id,),
            ).fetchall()
        return [AliasRecord.model_validate(row) for row in rows]

    def list_all(self) -> list[AliasRecord]:
        """Every alias that still counts for resolution, grouped-ready by entity.

        The same non-rejected set as :meth:`list_for_entity` in one read: the
        ER candidate universe is the whole institution table, so a query per
        entity would be one round trip per candidate for every document.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM entity_aliases WHERE review_status <> 'rejected' "
                "ORDER BY entity_id, id"
            ).fetchall()
        return [AliasRecord.model_validate(row) for row in rows]

    def get(self, alias_id: int) -> AliasRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM entity_aliases WHERE id = %s", (alias_id,)).fetchone()
        return AliasRecord.model_validate(row) if row else None

    def review_queue(self, limit: int = 100, offset: int = 0) -> AliasReviewPage:
        """Alias suggestions awaiting a human decision, oldest first."""
        with self.db.connection() as conn:
            total = conn.execute(
                "SELECT count(*) AS n FROM entity_aliases WHERE review_status = 'pending'"
            ).fetchone()
            rows = conn.execute(
                "SELECT * FROM entity_aliases WHERE review_status = 'pending' "
                "ORDER BY id LIMIT %s OFFSET %s",
                (limit, offset),
            ).fetchall()
        return AliasReviewPage(
            items=[AliasRecord.model_validate(row) for row in rows],
            total=int(total["n"]) if total else 0,
        )

    def confirm(self, alias_id: int, *, confirmed_by: str) -> AliasRecord:
        """Record the human approval of an alias suggestion.

        For a ``manual`` alias this is what arms the ER lock (types.py:
        manual aliases are authoritative). Raises ``ValueError`` for a missing
        or already-decided row so a stale console cannot silently flip a
        decision that was already taken.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE entity_aliases SET
                    review_status = 'confirmed',
                    confirmed_by = %s,
                    confirmed_at = COALESCE(confirmed_at, now())
                WHERE id = %s AND review_status IN ('pending', 'confirmed')
                RETURNING *
                """,
                (confirmed_by, alias_id),
            ).fetchone()
        if row is None:
            raise ValueError(f"alias {alias_id} does not exist or was rejected")
        return AliasRecord.model_validate(row)

    def reject(self, alias_id: int) -> AliasRecord:
        """Record the human refusal of an alias suggestion (append-only audit
        lives in ``review_audit``; the row keeps its evidence columns)."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE entity_aliases SET review_status = 'rejected'
                WHERE id = %s AND review_status IN ('pending', 'rejected')
                RETURNING *
                """,
                (alias_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"alias {alias_id} does not exist or was confirmed")
        return AliasRecord.model_validate(row)

    def create_if_missing(self, create: AliasCreate) -> AliasRecord | None:
        """Idempotent alias write; returns ``None`` when the alias already exists."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO entity_aliases
                    (entity_id, alias, alias_type, source_id, confidence, span_start,
                     span_end, quote, source_document_id, source_extraction_id,
                     confirmed_by, confirmed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (entity_id, alias, alias_type) DO NOTHING
                RETURNING *
                """,
                (
                    create.entity_id,
                    create.alias,
                    create.alias_type,
                    create.source_id,
                    create.confidence,
                    create.span_start,
                    create.span_end,
                    create.quote,
                    create.source_document_id,
                    create.source_extraction_id,
                    create.confirmed_by,
                    create.confirmed_at,
                ),
            ).fetchone()
        return AliasRecord.model_validate(row) if row else None

    def list_manual_for_entity(self, entity_id: int) -> list[AliasRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM entity_aliases WHERE entity_id = %s AND alias_type = 'manual' "
                "ORDER BY id",
                (entity_id,),
            ).fetchall()
        return [AliasRecord.model_validate(row) for row in rows]


class DocumentsRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def upsert(self, document: DocumentUpsert) -> DocumentRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO documents
                    (url, domain, kind, first_seen, last_seen, etag, last_modified,
                     robots_decision, robots_checked_at, http_status, http_method, http_body,
                     request_headers, source_id, extraction_family, entity_id, plan_state,
                     plan_confidence, plan_reason, role, text_sha256, dedupe_mode, dedupe_basis,
                     dedupe_similarity, dedupe_reason, dedupe_compared_document_id,
                     dedupe_simhash)
                VALUES (%s, %s, %s, COALESCE(%s, now()), COALESCE(%s, now()), %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s, 'evidence'),
                        %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (url) DO UPDATE SET
                    domain = EXCLUDED.domain,
                    kind = COALESCE(EXCLUDED.kind, documents.kind),
                    last_seen = COALESCE(EXCLUDED.last_seen, now()),
                    etag = COALESCE(EXCLUDED.etag, documents.etag),
                    last_modified = COALESCE(EXCLUDED.last_modified, documents.last_modified),
                    robots_decision = COALESCE(EXCLUDED.robots_decision, documents.robots_decision),
                    robots_checked_at = COALESCE(EXCLUDED.robots_checked_at,
                                                 documents.robots_checked_at),
                    http_status = COALESCE(EXCLUDED.http_status, documents.http_status),
                    http_method = CASE
                        WHEN EXCLUDED.http_method = 'GET' AND documents.http_method = 'POST'
                             AND EXCLUDED.http_body IS NULL
                        THEN documents.http_method ELSE EXCLUDED.http_method END,
                    http_body = COALESCE(EXCLUDED.http_body, documents.http_body),
                    request_headers = COALESCE(EXCLUDED.request_headers,
                                               documents.request_headers),
                    source_id = COALESCE(EXCLUDED.source_id, documents.source_id),
                    extraction_family = COALESCE(EXCLUDED.extraction_family,
                                                 documents.extraction_family),
                    entity_id = COALESCE(EXCLUDED.entity_id, documents.entity_id),
                    plan_state = COALESCE(EXCLUDED.plan_state, documents.plan_state),
                    plan_confidence = COALESCE(EXCLUDED.plan_confidence,
                                               documents.plan_confidence),
                    plan_reason = COALESCE(EXCLUDED.plan_reason, documents.plan_reason),
                    role = COALESCE(EXCLUDED.role, documents.role),
                    -- A recorded decision replaces the previous one wholesale:
                    -- a stored document whose reason is now '' must not keep
                    -- showing the earlier drop. Rows with no decision (304,
                    -- terminal) carry dedupe_mode NULL and leave it untouched.
                    text_sha256 = CASE WHEN EXCLUDED.dedupe_mode IS NOT NULL
                                       THEN EXCLUDED.text_sha256 ELSE documents.text_sha256 END,
                    dedupe_mode = CASE WHEN EXCLUDED.dedupe_mode IS NOT NULL
                                       THEN EXCLUDED.dedupe_mode ELSE documents.dedupe_mode END,
                    dedupe_basis = CASE WHEN EXCLUDED.dedupe_mode IS NOT NULL
                                        THEN EXCLUDED.dedupe_basis ELSE documents.dedupe_basis END,
                    dedupe_similarity = CASE WHEN EXCLUDED.dedupe_mode IS NOT NULL
                                             THEN EXCLUDED.dedupe_similarity
                                             ELSE documents.dedupe_similarity END,
                    dedupe_reason = CASE WHEN EXCLUDED.dedupe_mode IS NOT NULL
                                         THEN EXCLUDED.dedupe_reason
                                         ELSE documents.dedupe_reason END,
                    dedupe_compared_document_id = CASE
                        WHEN EXCLUDED.dedupe_mode IS NOT NULL
                        THEN EXCLUDED.dedupe_compared_document_id
                        ELSE documents.dedupe_compared_document_id END,
                    dedupe_simhash = CASE WHEN EXCLUDED.dedupe_mode IS NOT NULL
                                          THEN EXCLUDED.dedupe_simhash
                                          ELSE documents.dedupe_simhash END
                RETURNING *
                """,
                (
                    document.url,
                    document.domain,
                    document.kind,
                    document.first_seen,
                    document.last_seen,
                    document.etag,
                    document.last_modified,
                    document.robots_decision,
                    document.robots_checked_at,
                    document.http_status,
                    document.http_method,
                    _json(document.http_body),
                    _json(document.request_headers),
                    document.source_id,
                    document.extraction_family,
                    document.entity_id,
                    document.plan_state,
                    document.plan_confidence,
                    document.plan_reason,
                    document.role,
                    document.text_sha256,
                    document.dedupe_mode,
                    document.dedupe_basis,
                    document.dedupe_similarity,
                    document.dedupe_reason,
                    document.dedupe_compared_document_id,
                    document.dedupe_simhash,
                ),
            ).fetchone()
        assert row is not None
        return _document(row)

    def set_plan(
        self,
        document_id: int,
        *,
        source_id: str | None = None,
        extraction_family: str | None,
        entity_id: int | None,
        plan_state: str,
        plan_confidence: float | None = None,
        plan_reason: str | None = None,
        role: str | None = None,
        kind: str | None = None,
    ) -> DocumentRecord | None:
        """Persist a :class:`fmd.plan.DocumentPlan` on the document row.

        Deliberately an explicit UPDATE rather than ``upsert``: a plan is a
        decision about an existing document, and ``plan_state`` must be able to
        move backwards (e.g. ``linked`` → ``needs_review``) when evidence changes.
        ``role`` is only written when the planner supplies it; omitting it keeps
        the crawl-time classification. ``kind`` is the planned document kind
        (migration 0016), likewise never cleared by omission.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE documents SET
                    source_id = COALESCE(%s, source_id),
                    extraction_family = %s,
                    entity_id = %s,
                    plan_state = %s,
                    plan_confidence = %s,
                    plan_reason = %s,
                    role = COALESCE(%s, role),
                    kind = COALESCE(%s, kind)
                WHERE id = %s
                RETURNING *
                """,
                (
                    source_id,
                    extraction_family,
                    entity_id,
                    plan_state,
                    plan_confidence,
                    plan_reason,
                    role,
                    kind,
                    document_id,
                ),
            ).fetchone()
        return _document(row) if row else None

    def set_role(self, document_id: int, role: str) -> DocumentRecord | None:
        """Re-classify a document without touching its plan (migration 0004)."""
        with self.db.connection() as conn:
            row = conn.execute(
                "UPDATE documents SET role = %s WHERE id = %s RETURNING *",
                (role, document_id),
            ).fetchone()
        return _document(row) if row else None

    def set_entity_hint(self, document_id: int, entity_id: int) -> bool:
        """Fill a NULL entity from reference provenance; never overwrite a decision.

        ``institution_domains`` maps the document's host to exactly one
        institution, which is the same identity crawl stamps on discovered refs.
        The write is deliberately conditional: a stored entity (from a plan, a
        human decision or an earlier backfill) is an answer, not a gap, and this
        hint only fills gaps. Returns whether a row was written, so the caller's
        counter is the real number of filled documents (idempotent across runs).
        """
        with self.db.connection() as conn:
            row = conn.execute(
                "UPDATE documents SET entity_id = %s "
                "WHERE id = %s AND entity_id IS NULL RETURNING id",
                (int(entity_id), int(document_id)),
            ).fetchone()
        return row is not None

    def list_missing_entity(self, *, after_id: int = 0, limit: int = 500) -> list[DocumentRecord]:
        """Evidence documents with no entity yet, oldest first (hint backfill).

        Keyset-paged on ``id`` so the caller can walk the whole gap set while
        writing to it: a filled row leaves the set and the cursor never skips a
        row. Non-evidence roles are not extraction candidates and are excluded.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents "
                "WHERE entity_id IS NULL AND COALESCE(role, 'evidence') = 'evidence' "
                "AND id > %s ORDER BY id LIMIT %s",
                (int(after_id), int(limit)),
            ).fetchall()
        return [_document(row) for row in rows]

    def count_unplanned(self) -> dict[str, int]:
        """Documents extraction will not read, partitioned by *honest* outcome.

        Inventory and navigation documents were never extraction candidates, so
        they are counted as ``not_applicable`` — not as a family-detection
        failure. A byte-identical alias is ``duplicate``: it has a family and an
        entity (shared with its canonical) but extraction deliberately skips it.

        The remaining evidence buckets are split by whether a later planning run
        can still change the answer. ``missing_family``, ``needs_review`` and
        ``unresolved_entity`` are the actionable backlog. A document whose
        planning retry row is settled (``terminal``) or spent
        (``attempts >= max_attempts``) is an answer the automatic path will not
        revisit: it is counted ``settled``, or ``parked`` when its plan state is
        the human queue's ``needs_review``. That split is what keeps the
        unplanned tally from growing by one forever for every document the
        planner has already finished with (drained13ad: 1,041 unplanned, 1,095
        settled rows held out of the retry queue).
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT d.role, d.plan_state, d.plan_reason, d.extraction_family, "
                "d.entity_id, rs.terminal AS retry_terminal, "
                "COALESCE(rs.attempts, 0) AS retry_attempts, "
                "COALESCE(rs.max_attempts, 0) AS retry_max_attempts, count(*) AS n "
                "FROM documents d "
                "LEFT JOIN retry_state rs ON rs.subject_kind = 'document' "
                "AND rs.subject_id = d.id AND rs.stage = 'plan' "
                "GROUP BY d.role, d.plan_state, d.plan_reason, d.extraction_family, "
                "d.entity_id, rs.terminal, rs.attempts, rs.max_attempts"
            ).fetchall()
        counts: dict[str, int] = {}
        for row in rows:
            total = int(row["n"])
            role = row["role"] or "evidence"
            if role != "evidence":
                reason = "not_applicable"
            elif (row["plan_reason"] or "").startswith(_duplicate_reason_prefix()):
                reason = "duplicate"
            else:
                family = row["extraction_family"]
                entity = row["entity_id"]
                state = row["plan_state"]
                settled = bool(row["retry_terminal"]) or (
                    int(row["retry_max_attempts"]) > 0
                    and int(row["retry_attempts"]) >= int(row["retry_max_attempts"])
                )
                if family is not None and entity is not None and state != "needs_review":
                    # The extract queue can still read it (it applies its own
                    # admission-refusal exclusion), so it is not unplanned.
                    continue
                if state == "needs_review":
                    # The human queue is the consumer: parked means counted
                    # there, never silently re-read or left in the backlog.
                    reason = "parked" if settled else "needs_review"
                elif settled:
                    reason = "settled"
                elif family is None:
                    reason = "missing_family"
                elif entity is None:
                    reason = "unresolved_entity"
                else:
                    # Family and entity known but the document is held (an
                    # admission refusal): a recorded answer, not backlog.
                    reason = "settled"
            counts[reason] = counts.get(reason, 0) + total
        return counts

    def plan_evidence_rows(self, *, limit: int = 2000) -> list[dict[str, Any]]:
        """Evidence-role documents with their plan columns, for diagnosis.

        Wave v1-w5 (``classify-report``): the read-only inputs the family
        report replays — no decisions are made or written here. Ordered by id
        so a ``--limit`` cut is stable across runs.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT id, url, role, plan_state, plan_reason, "
                "extraction_family, entity_id, source_id "
                "FROM documents WHERE role = 'evidence' OR role IS NULL "
                "ORDER BY id LIMIT %s",
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_by_role(self, role: str, *, limit: int = 100, offset: int = 0) -> list[DocumentRecord]:
        """Documents of one role, oldest first (inventory ingest queue)."""
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE role = %s ORDER BY id LIMIT %s OFFSET %s",
                (role, limit, offset),
            ).fetchall()
        return [_document(row) for row in rows]

    def list_plan_candidates(
        self,
        *,
        limit: int = 500,
        force: bool = False,
        planner_version: str | None = None,
        retry_abstained: bool = False,
    ) -> list[DocumentRecord]:
        """Documents the planning stage (:mod:`fmd.orchestrate.plan`) must decide.

        The default queue is everything that *should* be extractable but is not:

        * ``plan_state IS NULL`` — never planned. Snapshot recovery, backfills
          and re-crawls that stored documents without running the planner land
          here; extraction skips them entirely (``list_extractable`` requires a
          family and an entity).
        * ``plan_state = 'planned'`` — Phase A deferrals (``defer_for_text``)
          still waiting for readable text.

        With ``force=True`` the queue widens to *decided* documents
        (``linked`` / ``needs_review`` / ``abstained`` / ``not_applicable``)
        that may be stale at the current planner version: rows whose
        ``plan_reason`` is missing or planner-shaped but carries no
        ``plan_v<planner_version>`` stamp. Reasons the planner does not write —
        the free prose human review leaves on a decision — are never returned,
        so a manual link or exclusion cannot be overwritten by a re-plan.

        ``retry_abstained=True`` (``fmd plan --retry-abstained``) adds the
        retry path for planner abstentions: ``abstained`` / ``needs_review``
        rows whose reason is planner-shaped, regardless of the planner-version
        stamp (unlike ``force``, a retry asks "did the inputs change?" at the
        very same version). A retry row that is backing off or exhausted is
        skipped (no row = never retried = due now), a ``terminal`` row is a
        settled verdict and is never re-armed here (the planning pass re-opens
        one itself, after clearing its row, when a settlement input changed),
        and a document a human reviewed is never returned: the audit trail
        outranks any retry. ``force`` wins when both are set (it is the only
        way back from a terminal row).
        """
        if retry_abstained and not force:
            with self.db.connection() as conn:
                rows = conn.execute(
                    "SELECT d.* "
                    + _plan_retry_selection_sql()
                    + "AND NOT EXISTS (SELECT 1 FROM retry_state rs "
                    "  WHERE rs.subject_kind = 'document' AND rs.subject_id = d.id "
                    "  AND rs.stage = 'plan' "
                    "  AND (rs.terminal OR rs.next_retry_at > now() "
                    "       OR rs.attempts >= rs.max_attempts)) "
                    "ORDER BY d.id LIMIT %s",
                    (limit,),
                ).fetchall()
            return [_document(row) for row in rows]
        if not force:
            with self.db.connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE "
                    "(plan_state IS NULL OR plan_state = 'planned') "
                    "AND (http_status IS NULL OR http_status NOT IN (404, 410)) "
                    "ORDER BY id LIMIT %s",
                    (limit,),
                ).fetchall()
            return [_document(row) for row in rows]

        stale_filter = ""
        params: list[Any] = [limit]
        if planner_version:
            # Coarse SQL exclusion of rows already stamped at the current
            # version; the caller re-checks precisely via fmd.plan.versioning.
            # IS DISTINCT FROM keeps crawl-era rows (plan_reason IS NULL):
            # a plain NOT (reason = …) would evaluate to NULL and drop them.
            stale_filter = (
                " AND plan_reason IS DISTINCT FROM %s"
                " AND (plan_reason IS NULL OR plan_reason NOT LIKE %s)"
            )
            params = [f"plan_v{planner_version}", f"%|plan_v{planner_version}", limit]
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE plan_state IN "
                "('linked', 'needs_review', 'abstained', 'not_applicable') "
                "AND (http_status IS NULL OR http_status NOT IN (404, 410)) "
                "AND ("
                + _planner_shaped_reason_sql()
                + ")"
                + stale_filter
                + " ORDER BY id LIMIT %s",
                tuple(params),
            ).fetchall()
        return [_document(row) for row in rows]

    def count_plan_retry_terminal(self) -> int:
        """Planner-shaped abstentions held by a settled (terminal) verdict.

        The ``--retry-abstained`` queue excludes these rows; the count makes
        the exclusion observable as ``plan.skipped_terminal``, so a re-decision
        regression shows up as a shrinking hold count instead of a silent
        re-read of the same bytes every cycle.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT count(*) AS n "
                + _plan_retry_selection_sql()
                + "AND EXISTS (SELECT 1 FROM retry_state rs "
                "  WHERE rs.subject_kind = 'document' AND rs.subject_id = d.id "
                "  AND rs.stage = 'plan' AND rs.terminal)"
            ).fetchone()
        return int(row["n"]) if row else 0

    def list_terminal_plan_retries(
        self, limit: int = 5000, *, after_id: int = 0
    ) -> list[tuple[DocumentRecord, str | None]]:
        """Terminal planning verdicts with the reason they were settled on.

        The planning pass re-opens a settled verdict only when an input it
        depended on changed (the entity hint appeared, the planner version
        moved); that input identity is carried in ``retry_state.last_reason``
        (see :mod:`fmd.orchestrate.retry`). Rows a human decided, non-evidence
        roles (never extraction candidates) and dead URLs are excluded here: a
        person's decision is final and a 404/410 is settled by the URL itself,
        never by a planner.

        Returns ``(document, last_reason)`` pairs oldest first, keyset-paged on
        document id (``after_id``) and bounded by ``limit`` so one pass can scan
        the ledger in pages without ever looping unboundedly.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT d.*, rs.last_reason AS retry_reason "
                "FROM retry_state rs "
                "JOIN documents d ON d.id = rs.subject_id "
                "WHERE rs.subject_kind = 'document' AND rs.stage = 'plan' "
                "AND rs.terminal AND d.id > %s "
                "AND COALESCE(d.role, 'evidence') = 'evidence' "
                "AND (d.http_status IS NULL OR d.http_status NOT IN (404, 410)) "
                "AND NOT EXISTS (SELECT 1 FROM review_audit r "
                "  WHERE r.kind = 'document' AND r.subject_id = d.id) "
                "ORDER BY d.id LIMIT %s",
                (int(after_id), int(limit)),
            ).fetchall()
        return [(_document(row), row.get("retry_reason")) for row in rows]

    def settle_terminal_http(self) -> dict[str, int]:
        """Reject 404/410 documents for good and drop their retry rows.

        A 404/410 is the URL saying it is gone: no planning or retry can change
        that answer. The row keeps the verdict (``plan_state='not_applicable'``,
        ``plan_reason='http_404'`` / ``'http_410'``) unless a human already
        decided it, and every retry row for the document and its snapshots is
        deleted. Idempotent: a settled document is not rewritten and has no
        rows left. Returns ``{"rejected": <rows written>, "retries_cleared":
        <retry rows deleted>}``.
        """
        with self.db.connection() as conn:
            updated = conn.execute(
                """
                UPDATE documents d SET
                    plan_state = 'not_applicable',
                    plan_reason = 'http_' || d.http_status::text
                WHERE d.http_status IN (404, 410)
                  AND NOT EXISTS (SELECT 1 FROM review_audit r
                                  WHERE r.kind = 'document' AND r.subject_id = d.id)
                  AND (d.plan_state IS DISTINCT FROM 'not_applicable'
                       OR d.plan_reason IS DISTINCT FROM 'http_' || d.http_status::text)
                RETURNING d.id
                """
            ).fetchall()
            cleared = conn.execute(
                """
                WITH gone AS (
                    SELECT 'document' AS subject_kind, id AS subject_id
                    FROM documents WHERE http_status IN (404, 410)
                    UNION ALL
                    SELECT 'snapshot', s.id
                    FROM snapshots s
                    JOIN documents d ON d.id = s.document_id
                    WHERE d.http_status IN (404, 410)
                )
                DELETE FROM retry_state r USING gone g
                WHERE r.subject_kind = g.subject_kind AND r.subject_id = g.subject_id
                """
            )
        return {
            "rejected": len(updated),
            "retries_cleared": int(getattr(cleared, "rowcount", 0) or 0),
        }

    def counts_by_role(self) -> dict[str, int]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT role, count(*) AS n FROM documents GROUP BY role ORDER BY role"
            ).fetchall()
        return {str(row["role"]): int(row["n"]) for row in rows}

    def list_needs_review(self, limit: int = 100) -> list[DocumentRecord]:
        """Ambiguous plans awaiting a human decision (WS-G review queue source)."""
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE plan_state = 'needs_review' "
                "ORDER BY last_seen DESC NULLS LAST, id LIMIT %s",
                (limit,),
            ).fetchall()
        return [_document(row) for row in rows]

    def review_queue(self, limit: int = 100, offset: int = 0) -> DocumentReviewPage:
        """Ambiguous documents to resolve, least-confident plan first.

        Ordered deterministically: the planner's weakest link comes first, then
        most-recently-seen, then id, so pagination is stable while the queue
        changes underneath a reviewer.
        """
        with self.db.connection() as conn:
            total = conn.execute(
                "SELECT count(*) AS n FROM documents WHERE plan_state = 'needs_review'"
            ).fetchone()
            rows = conn.execute(
                "SELECT * FROM documents WHERE plan_state = 'needs_review' "
                "ORDER BY plan_confidence ASC NULLS LAST, last_seen DESC NULLS LAST, id "
                "LIMIT %s OFFSET %s",
                (limit, offset),
            ).fetchall()
        return DocumentReviewPage(
            items=[_document(row) for row in rows],
            total=int(total["n"]) if total else 0,
        )

    def review_link_entity(
        self,
        document_id: int,
        entity_id: int,
        *,
        reason: str | None = None,
    ) -> DocumentRecord | None:
        """Resolve an ambiguous plan by naming the entity, human-decided.

        Deliberately not :meth:`set_plan`, which would null out
        ``extraction_family``; a review decision must only write what it
        decided (entity link + state), never re-decide the extraction plan.
        ``plan_reason`` records that a human resolved it, keeping the planner's
        original reason readable in the audit row instead.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE documents SET
                    entity_id = %s,
                    plan_state = 'linked',
                    plan_confidence = 1.0,
                    plan_reason = %s
                WHERE id = %s AND plan_state IN ('needs_review', 'linked')
                RETURNING *
                """,
                (entity_id, reason or "resolved by human review (link_entity)", document_id),
            ).fetchone()
            if row:
                # A human decision is final for the machine: clear the retry
                # ledger so the next run gets a fresh budget instead of the
                # backoff the automation left behind.
                _clear_retry_for_document(conn, document_id)
        return _document(row) if row else None

    def review_mark_not_applicable(
        self,
        document_id: int,
        *,
        reason: str | None = None,
    ) -> DocumentRecord | None:
        """Take an ambiguous document out of the extraction plan by decision."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE documents SET
                    plan_state = 'not_applicable',
                    plan_confidence = 1.0,
                    plan_reason = %s
                WHERE id = %s AND plan_state IN ('needs_review', 'not_applicable')
                RETURNING *
                """,
                (reason or "resolved by human review (mark_not_applicable)", document_id),
            ).fetchone()
            if row:
                _clear_retry_for_document(conn, document_id)
        return _document(row) if row else None

    def get(self, document_id: int) -> DocumentRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = %s", (document_id,)).fetchone()
        return _document(row) if row else None

    def get_by_url(self, url: str) -> DocumentRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE url = %s", (url,)).fetchone()
        return _document(row) if row else None

    def duplicate_canonical(self, document_id: int) -> int | None:
        """Lowest evidence document id sharing this document's latest bytes.

        Crawl dedupe only compares bytes inside one document URL, so the same
        page can be stored under several URLs. Two evidence documents are the
        same page when their *latest* snapshots share a sha256; the canonical is
        the lowest id, which makes the relation stable and every alias point at
        the same document.

        Returns ``None`` when the document has no snapshot, its own id when it
        is canonical (or unique), and the canonical id when it is an alias.
        Non-evidence roles never join the group: an inventory or navigation row
        is not an extraction candidate and must not shadow evidence bytes.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                WITH mine AS (
                    SELECT sha256 FROM snapshots
                    WHERE document_id = %s
                    ORDER BY fetched_at DESC NULLS LAST, id DESC
                    LIMIT 1
                ), candidates AS (
                    SELECT DISTINCT s.document_id
                    FROM snapshots s
                    JOIN documents d ON d.id = s.document_id
                    WHERE s.sha256 = (SELECT sha256 FROM mine)
                      AND COALESCE(d.role, 'evidence') = 'evidence'
                ), latest AS (
                    SELECT DISTINCT ON (s.document_id) s.document_id, s.sha256
                    FROM snapshots s
                    WHERE s.document_id IN (SELECT document_id FROM candidates)
                    ORDER BY s.document_id, s.fetched_at DESC NULLS LAST, s.id DESC
                )
                SELECT min(document_id) AS canonical
                FROM latest
                WHERE sha256 = (SELECT sha256 FROM mine)
                """,
                (document_id,),
            ).fetchone()
        if row is None or row["canonical"] is None:
            return None
        return int(row["canonical"])

    def list_by_domain(self, domain: str, limit: int = 100) -> list[DocumentRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE domain = %s "
                "ORDER BY last_seen DESC NULLS LAST LIMIT %s",
                (domain, limit),
            ).fetchall()
        return [_document(row) for row in rows]

    # ------------------------------------------------------------------ retries
    def record_retry(
        self,
        document_id: int,
        *,
        stage: RetryStage,
        reason: str | None,
        max_attempts: int,
        backoff_s: int,
        max_backoff_s: int,
    ) -> RetryStateRecord:
        """Record one failure and schedule the next attempt (migration 0015)."""
        with self.db.connection() as conn:
            row = _record_retry(
                conn,
                subject_kind="document",
                subject_id=document_id,
                stage=stage,
                reason=reason,
                max_attempts=max_attempts,
                backoff_s=backoff_s,
                max_backoff_s=max_backoff_s,
            )
        return RetryStateRecord.model_validate(row)

    def settle_retry(
        self, document_id: int, *, stage: RetryStage, reason: str | None = None
    ) -> RetryStateRecord:
        """Keep a terminal verdict in the ledger instead of deleting the row.

        A content verdict is a decision, not a host condition: deleting its row
        would re-arm the document ("no row = never retried = due now") and the
        retry queue would re-read the same bytes every cycle. The row is
        upserted with ``terminal = true``; the retry queue excludes it and only
        ``--force`` (or a human review action, which deletes it, or the
        planning pass re-opening a stale settlement) brings the document back.
        Idempotent: settling again updates the same row and never increments
        ``attempts``.
        """
        with self.db.connection() as conn:
            row = _settle_retry(
                conn,
                subject_kind="document",
                subject_id=document_id,
                stage=stage,
                reason=reason,
            )
        return RetryStateRecord.model_validate(row)

    def clear_retry(self, document_id: int, *, stage: RetryStage) -> int:
        """Delete the retry row after a success; returns rows deleted."""
        with self.db.connection() as conn:
            return _clear_retry(conn, subject_kind="document", subject_id=document_id, stage=stage)

    def get_retry(self, document_id: int, *, stage: RetryStage) -> RetryStateRecord | None:
        with self.db.connection() as conn:
            row = _get_retry(conn, subject_kind="document", subject_id=document_id, stage=stage)
        return RetryStateRecord.model_validate(row) if row else None

    def list_exhausted_retries(
        self,
        *,
        stages: Sequence[RetryStage] = ("acquire", "plan"),
        limit: int = 500,
    ) -> list[RetryStateRecord]:
        """Spent-but-unsettled document rows, oldest first (legacy repair).

        A row at or above its bound that is not ``terminal`` is a lie about
        remaining work: the stage stopped retrying but the ledger still reads
        as an open attempt to every queue and drain probe. The caller settles
        them through the one bound mechanism, which makes the scan idempotent
        (a settled row no longer matches) and bounded (``limit`` per pass).
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM retry_state "
                "WHERE subject_kind = 'document' AND stage = ANY(%s) "
                "AND NOT terminal AND attempts >= max_attempts "
                "ORDER BY updated_at, subject_id, stage LIMIT %s",
                (list(stages), int(limit)),
            ).fetchall()
        return [RetryStateRecord.model_validate(row) for row in rows]

    # ------------------------------------------------------------- ingest marks
    def get_ingest_mark(self, document_id: int, *, extractor: str) -> IngestMarkRecord | None:
        """The last completed ingest of this document by one extractor."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM document_ingests WHERE document_id = %s AND extractor = %s",
                (document_id, extractor),
            ).fetchone()
        return IngestMarkRecord.model_validate(row) if row else None

    def record_ingest_mark(self, mark: IngestMarkCreate) -> IngestMarkRecord:
        """Remember one completed ingest (idempotent on document+extractor).

        The marker is state, not evidence: a re-ingest of changed bytes or a new
        extractor version replaces the stored sha/version instead of appending.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO document_ingests
                    (document_id, extractor, extractor_version, snapshot_sha256)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (document_id, extractor) DO UPDATE SET
                    extractor_version = EXCLUDED.extractor_version,
                    snapshot_sha256 = EXCLUDED.snapshot_sha256,
                    ingested_at = now()
                RETURNING *
                """,
                (
                    int(mark.document_id),
                    mark.extractor,
                    mark.extractor_version,
                    mark.snapshot_sha256,
                ),
            ).fetchone()
        assert row is not None
        return IngestMarkRecord.model_validate(row)

    def has_human_review(self, document_id: int) -> bool:
        """Whether a human ever decided this document (append-only audit).

        The retry machinery reads this before parking a document: a person's
        decision survives every later automatic failure.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM review_audit "
                "WHERE kind = 'document' AND subject_id = %s) AS decided",
                (document_id,),
            ).fetchone()
        return bool(row and row["decided"])


class ReviewAuditRepo:
    """Append-only log of every human review action (migration 0008).

    One row per action with the subject's previous review-relevant state, so
    the console can show the trail next to each item and an operator can
    reconstruct what the queue looked like when a decision was taken. There is
    no update and no delete: a mistaken action is corrected by a further
    action, never by editing the log.
    """

    def __init__(self, database: Database) -> None:
        self.db = database

    def record(self, audit: ReviewAuditCreate) -> ReviewAuditRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO review_audit
                    (kind, subject_id, action, previous_state, details_json, decided_by)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    audit.kind,
                    audit.subject_id,
                    audit.action,
                    _json(audit.previous_state) if audit.previous_state else "{}",
                    _json(audit.details),
                    audit.decided_by,
                ),
            ).fetchone()
        assert row is not None
        return ReviewAuditRecord.model_validate(row)

    def list_for_subject(
        self,
        kind: str,
        subject_id: int,
        *,
        limit: int = 50,
    ) -> list[ReviewAuditRecord]:
        """The trail for one queue item, newest decision first."""
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM review_audit WHERE kind = %s AND subject_id = %s "
                "ORDER BY id DESC LIMIT %s",
                (kind, subject_id, limit),
            ).fetchall()
        return [ReviewAuditRecord.model_validate(row) for row in rows]


class InstitutionDomainsRepo:
    """The institution-site crawl queue (migration 0004).

    Inventory ingest writes a row per discovered domain; TODO-free by design,
    the state machine is explicitly ``pending -> queued -> planned -> skipped``.
    A re-ingest never resets a domain that is already queued or planned, so an
    idempotent run does not duplicate crawl work.
    """

    def __init__(self, database: Database) -> None:
        self.db = database

    def upsert(self, seed: InstitutionDomainSeed) -> InstitutionDomainRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO institution_domains
                    (domain, seed_url, entity_id, discovered_by, priority, reason, state,
                     first_seen, last_seen)
                VALUES (%s, %s, %s, %s, %s, %s, 'pending', now(), now())
                ON CONFLICT (domain) DO UPDATE SET
                    seed_url = EXCLUDED.seed_url,
                    entity_id = COALESCE(EXCLUDED.entity_id, institution_domains.entity_id),
                    discovered_by = COALESCE(EXCLUDED.discovered_by,
                                             institution_domains.discovered_by),
                    -- A re-ingest knows less than the last targeting pass (it sees
                    -- type/website only, never entity names or programmes), so it
                    -- may raise a priority but never lower one.
                    priority = GREATEST(institution_domains.priority, EXCLUDED.priority),
                    reason = COALESCE(EXCLUDED.reason, institution_domains.reason),
                    last_seen = now()
                RETURNING *
                """,
                (
                    seed.domain,
                    seed.seed_url,
                    seed.entity_id,
                    seed.discovered_by,
                    seed.priority,
                    seed.reason,
                ),
            ).fetchone()
        assert row is not None
        return _institution_domain(row)

    def upsert_many(self, seeds: Iterable[InstitutionDomainSeed]) -> int:
        return sum(1 for seed in seeds if self.upsert(seed) is not None)

    def list_candidates(
        self,
        limit: int | None = 500,
        *,
        recrawl_after_days: float | None = None,
        caps_version: str | None = None,
    ) -> list[InstitutionDomainRecord]:
        """Every domain still worth crawling, highest priority first.

        With ``recrawl_after_days`` a ``planned`` domain becomes a candidate
        again when it was crawled longer ago than that, or when it was crawled
        under a different ``caps_version`` (the per-domain page/document caps
        changed, so the old crawl no longer answers the current question).
        Without it the historical one-shot behaviour is unchanged.
        ``limit=None`` returns the whole backlog: the caller ranks every row
        (name-aware targeting) and applies its own cap afterwards, so a fixed
        window ordered by the older stored priority cannot hide a domain.

        A domain cooling down after a failed turn (``retry_after`` in the
        future, migration 0028) is not a candidate: re-selecting it would only
        re-mark the row the admission query already refuses.
        """
        bounded = "" if limit is None else " LIMIT %s"
        if recrawl_after_days is None:
            with self.db.connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM institution_domains WHERE state IN ('pending', 'queued') "
                    "AND (retry_after IS NULL OR retry_after <= now()) "
                    "ORDER BY priority DESC, domain" + bounded,
                    () if limit is None else (limit,),
                ).fetchall()
            return [_institution_domain(row) for row in rows]
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM institution_domains
                WHERE (retry_after IS NULL OR retry_after <= now())
                  AND (state IN ('pending', 'queued')
                   OR (state = 'planned' AND (
                        last_crawled_at IS NULL
                        OR last_crawled_at < now() - (%s * interval '1 day')
                        OR caps_version IS DISTINCT FROM %s)))
                ORDER BY priority DESC, domain"""
                + bounded,
                (
                    (float(recrawl_after_days), caps_version)
                    if limit is None
                    else (float(recrawl_after_days), caps_version, limit)
                ),
            ).fetchall()
        return [_institution_domain(row) for row in rows]

    def list_by_state(self, state: str, limit: int = 500) -> list[InstitutionDomainRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM institution_domains WHERE state = %s "
                "ORDER BY priority DESC, domain LIMIT %s",
                (state, limit),
            ).fetchall()
        return [_institution_domain(row) for row in rows]

    def list_for_cycle(self, limit: int) -> list[InstitutionDomainRecord]:
        """Queued domains for one crawl cycle, in admission order.

        Highest priority first (the ingest targeting already ranks the domains
        that most plausibly run our programme), and a domain whose BFS cursor
        is incomplete before a fresh one: a partial walk (``resume_pending``)
        only converges if it is continued, while ``max_pages_per_domain``
        bounds how long one domain can hold the queue.

        Within those bands the least recently admitted goes first, so the
        whole queued set advances: ``last_queued_at`` is refreshed when a domain
        is admitted/promoted, never by the mere read. A domain cooling down
        after a failed turn (migration 0028) is not admitted before its
        ``retry_after``: that is what stops a blocked/404 domain from being
        re-admitted every cycle.
        """
        if limit <= 0:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM institution_domains WHERE state = 'queued' "
                "AND (retry_after IS NULL OR retry_after <= now()) "
                "ORDER BY resume_pending DESC, priority DESC, "
                "last_queued_at ASC NULLS FIRST, domain LIMIT %s",
                (limit,),
            ).fetchall()
        return [_institution_domain(row) for row in rows]

    def promote(self, limit: int, *, reason: str | None = None) -> list[str]:
        """Move up to ``limit`` pending domains into the crawl queue.

        The backlog is processed over several cycles instead of being frozen:
        the highest-priority pending domains become ``queued`` (refreshing
        ``last_queued_at`` so they join the admission order). Bounded by the
        caller's registry-driven batch size; returns the promoted domains.
        """
        if limit <= 0:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                UPDATE institution_domains
                SET state = 'queued',
                    last_queued_at = now(),
                    reason = COALESCE(%s, reason)
                WHERE domain IN (
                    SELECT domain FROM institution_domains
                    WHERE state = 'pending'
                    ORDER BY priority DESC, domain
                    LIMIT %s
                )
                RETURNING domain
                """,
                (reason, limit),
            ).fetchall()
        return [str(row["domain"]) for row in rows]

    def has_pending(self) -> bool:
        """True when admission could take a domain now - the same queries it uses.

        Admission is :meth:`list_for_cycle` (queued, not cooling) and, when that
        is empty, :meth:`promote` of the pending backlog. The probe asks exactly
        those questions (without mutating anything) so it can never disagree
        with what a cycle would admit: a queued domain cooling down after a
        failed turn is not pending work a cycle could do now, and a pending row
        is, because admission promotes it rather than ignoring it.

        An operator who wants a shorter run bounds it with ``--max-cycles``; the
        remaining backlog is then reported in the drain stop record instead of
        being pretended drained.
        """
        if self.list_for_cycle(1):
            return True
        # Mirrors promote(): every pending row is promotable, in its order.
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM institution_domains WHERE state = 'pending' LIMIT 1"
            ).fetchone()
        return row is not None

    def list_entity_hints(self, limit: int = 5000) -> list[InstitutionDomainRecord]:
        """Every linked domain, whatever its queue state.

        A domain already crawled (``planned``) or skipped still identifies the
        same institution: entity hints must not be limited to the ``queued``
        tail or every link an earlier run established is lost.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM institution_domains WHERE entity_id IS NOT NULL "
                "ORDER BY priority DESC, domain LIMIT %s",
                (limit,),
            ).fetchall()
        return [_institution_domain(row) for row in rows]

    def entity_for_host(self, host: str) -> int | None:
        """The entity a URL host belongs to, or ``None`` when the host is unknown.

        A document may be served from a subdomain (``files.ruhsraj.org``) of the
        registrable domain the inventory linked (``ruhsraj.org``), and the
        inventory may have stored the seed host with its ``www.`` prefix while
        ``documents.domain`` holds the registrable domain: :mod:`fmd.domains`
        normalises both sides and matches on whole host labels only. The
        longest matching domain wins, so a specific institution domain always
        outranks a broader one. Never guesses: an unknown host - or one whose
        longest match is split between two entities - has no answer.
        """
        value = normalise_host(host)
        if not value:
            return None
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT domain, entity_id FROM institution_domains "
                "WHERE entity_id IS NOT NULL AND lower(rtrim(domain, '.')) = ANY(%s)",
                (seed_variants(value),),
            ).fetchall()
        by_host = {str(row["domain"]): int(row["entity_id"]) for row in rows}
        return best_entity_match(value, by_host)

    def entity_hints(self) -> dict[str, int]:
        """Every stored domain spelling that names an entity, as one mapping.

        The batch form of :meth:`entity_for_host` for callers that resolve many
        documents: one read, then :func:`fmd.domains.best_entity_match` per
        host. The matching rule stays in one place; this only loads its input.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT domain, entity_id FROM institution_domains WHERE entity_id IS NOT NULL"
            ).fetchall()
        return {str(row["domain"]): int(row["entity_id"]) for row in rows}

    def mark(
        self,
        domains: Iterable[str],
        state: str,
        *,
        reason: str | None = None,
        caps_version: str | None = None,
        admitted: bool = False,
        resume: bool = False,
    ) -> int:
        """Move domains in the queue, recording when/under what caps they were crawled.

        ``planned`` means "the crawl happened": it stamps ``last_crawled_at``
        and the cap fingerprint so the next ingest can decide whether the
        domain is due again (migration 0016). It also clears the retry
        bookkeeping (migration 0028): a successful sweep starts the next
        recrawl with a fresh attempt budget.

        ``last_queued_at`` is the admission order (``list_for_cycle``). It moves
        only when a domain actually enters or leaves the queue head:

        * a transition *into* ``queued`` (promotion from ``pending`` or a
          recrawl requeue) stamps it;
        * ``admitted=True`` stamps it for a domain that just finished its crawl
          turn and stays queued.

        A plain re-mark of an already-queued domain (the ingest selecting the
        same top-N every cycle) keeps the timestamp. Refreshing it there made
        every queued row share one timestamp again, defeating the rotation:
        the same domains were admitted every cycle while 200 waited.

        ``resume=True`` marks a partial walk whose BFS cursor must be
        continued: it sets ``resume_pending`` (so the next admission takes it
        before a fresh domain) and gives the continued walk a fresh attempt
        budget, because it made progress. ``planned``/``skipped`` clear the
        flag; a ``skipped`` row is terminal until a recrawl requeues it.
        """
        names = [domain for domain in dict.fromkeys(domains) if domain]
        if not names:
            return 0
        with self.db.connection() as conn:
            row = conn.execute(
                "UPDATE institution_domains SET state = %s, "
                "reason = COALESCE(%s, reason), "
                "last_queued_at = CASE WHEN %s = 'queued' AND (state <> 'queued' OR %s) "
                "                     THEN now() ELSE last_queued_at END, "
                "last_crawled_at = CASE WHEN %s = 'planned' THEN now() ELSE last_crawled_at END, "
                "caps_version = CASE WHEN %s = 'planned' THEN COALESCE(%s, caps_version) "
                "                    ELSE caps_version END, "
                "attempts = CASE WHEN %s = 'planned' OR %s THEN 0 ELSE attempts END, "
                "retry_after = CASE WHEN %s IN ('planned', 'skipped') OR %s THEN NULL "
                "                   ELSE retry_after END, "
                "resume_pending = CASE WHEN %s IN ('planned', 'skipped') THEN false "
                "                      WHEN %s THEN true ELSE resume_pending END "
                "WHERE domain = ANY(%s)",
                (
                    state,
                    reason,
                    state,
                    admitted,
                    state,
                    state,
                    caps_version,
                    state,
                    resume,
                    state,
                    resume,
                    state,
                    resume,
                    names,
                ),
            )
        return int(getattr(row, "rowcount", 0) or 0)

    def record_turn_failure(
        self,
        domains: Iterable[str],
        *,
        reason: str,
        max_attempts: int,
        cooldown_s: float,
        terminal: bool = False,
    ) -> dict[str, list[str]]:
        """Record one failed crawl turn per domain (migration 0028).

        A transient failure (robots disallow, unreachable, blocked, timeout,
        5xx) puts the domain into a cooldown: it stays ``queued`` with
        ``retry_after`` set and is not admitted before it elapses, then comes
        back with its cursor intact. After ``max_attempts`` failed turns - or
        at once for a ``terminal`` reason such as 404/410, which is an answer
        about the URL and never gets better - the domain is parked as
        ``skipped`` with ``reason`` recorded.

        Returns ``{"cooled": [...], "terminal": [...]}`` so the caller can
        log/incident the parked domains and finalise only their cursors.
        A domain already ``planned``/``skipped`` is left untouched (the queue
        may have moved it meanwhile).
        """
        names = [domain for domain in dict.fromkeys(domains) if domain]
        if not names:
            return {"cooled": [], "terminal": []}
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                UPDATE institution_domains SET
                    attempts = attempts + 1,
                    reason = %s,
                    state = CASE WHEN %s OR attempts + 1 >= %s
                                 THEN 'skipped' ELSE 'queued' END,
                    retry_after = CASE WHEN %s OR attempts + 1 >= %s
                                       THEN NULL
                                       ELSE now() + (%s * interval '1 second') END,
                    resume_pending = CASE WHEN %s OR attempts + 1 >= %s
                                          THEN false ELSE resume_pending END
                WHERE domain = ANY(%s) AND state NOT IN ('planned', 'skipped')
                RETURNING domain, state
                """,
                (
                    reason,
                    terminal,
                    max_attempts,
                    terminal,
                    max_attempts,
                    float(cooldown_s),
                    terminal,
                    max_attempts,
                    names,
                ),
            ).fetchall()
        outcome: dict[str, list[str]] = {"cooled": [], "terminal": []}
        for row in rows:
            bucket = "terminal" if row["state"] == "skipped" else "cooled"
            outcome[bucket].append(str(row["domain"]))
        return outcome

    def set_priority(self, domain: str, priority: int, *, reason: str | None = None) -> None:
        with self.db.connection() as conn:
            conn.execute(
                "UPDATE institution_domains SET priority = %s, "
                "reason = COALESCE(%s, reason) WHERE domain = %s",
                (priority, reason, domain),
            )

    def counts_by_state(self) -> dict[str, int]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT state, count(*) AS n FROM institution_domains GROUP BY state ORDER BY state"
            ).fetchall()
        return {str(row["state"]): int(row["n"]) for row in rows}


def _resume_conditions(
    *,
    alias: str,
    tool_version: str | None,
    prompt_versions: Sequence[str] | None,
    model: str | None,
    derivation_version: str | None = None,
    schema_versions: Sequence[str] | None = None,
) -> tuple[list[str], list[Any]]:
    """The resume-key comparison terms for one extractions alias.

    The key is ``(tool_version, prompt_version, model, schema_version,
    derivation_version)``: only terms the caller supplies compare. Derivation
    lives in ``structure_json`` (no column): a legacy row without the stamp
    yields SQL NULL and never matches, so it is stale exactly once.
    """
    conditions: list[str] = []
    params: list[Any] = []
    if tool_version is not None:
        conditions.append(f"{alias}.tool_version = %s")
        params.append(tool_version)
    if prompt_versions:
        conditions.append(f"{alias}.prompt_version = ANY(%s)")
        params.append(list(prompt_versions))
    if model is not None:
        conditions.append(f"{alias}.model = %s")
        params.append(model)
    if schema_versions:
        conditions.append(f"{alias}.schema_version = ANY(%s)")
        params.append(list(schema_versions))
    if derivation_version is not None:
        conditions.append(f"{alias}.structure_json->>'derivation_version' = %s")
        params.append(derivation_version)
    return conditions, params


def _resume_key_clause(
    *,
    tool_version: str | None,
    prompt_versions: Sequence[str] | None,
    model: str | None,
    snapshot_alias: str,
    resume_partial: bool = False,
    derivation_version: str | None = None,
    schema_versions: Sequence[str] | None = None,
) -> tuple[str, list[Any]]:
    """The ``NOT EXISTS`` predicate for the extraction resume key.

    ``(tool_version, prompt_version, model, schema_version,
    derivation_version)`` is one key: only fields the caller supplies are
    compared, and an extraction counts as "done" only when every supplied
    field matches. The extractor's ``_already_extracted`` applies the
    identical rule to one snapshot, so SQL selection and the per-document
    skip can never disagree about what is already done.

    With ``resume_partial`` an extraction whose latest matching row left failed
    windows or capped pages is not "done" either: the snapshot stays selected so
    the chunked resume retries it instead of waiting for ``--force`` (migration
    0015 retry semantics).
    """
    conditions, params = _resume_conditions(
        alias="x",
        tool_version=tool_version,
        prompt_versions=prompt_versions,
        model=model,
        derivation_version=derivation_version,
        schema_versions=schema_versions,
    )
    if not conditions:
        return "", []
    clause = (
        "NOT EXISTS (SELECT 1 FROM extractions x "
        f"WHERE x.snapshot_id = {snapshot_alias}.id AND " + " AND ".join(conditions) + ")"
    )
    if not resume_partial:
        return clause, params
    inner_conditions, inner_params = _resume_conditions(
        alias="x2",
        tool_version=tool_version,
        prompt_versions=prompt_versions,
        model=model,
        derivation_version=derivation_version,
        schema_versions=schema_versions,
    )
    partial = (
        "EXISTS (SELECT 1 FROM extractions x"
        " WHERE x.id = (SELECT max(x2.id) FROM extractions x2"
        f"   WHERE x2.snapshot_id = {snapshot_alias}.id AND " + " AND ".join(inner_conditions) + ")"
        " AND (CASE WHEN jsonb_typeof("
        "         x.structure_json->'chunking'->'failed_windows') = 'array'"
        "       THEN jsonb_array_length("
        "         x.structure_json->'chunking'->'failed_windows') ELSE 0 END > 0"
        "     OR x.structure_json->'chunking'->>'budget_exhausted' = 'true'))"
    )
    return f"({clause} OR {partial})", params + inner_params


def _queue_order(prefer_unprocessed: bool) -> tuple[str, list[Any]]:
    """Stable queue order shared by every acquire/extract selection.

    Priority comes from ``config/plan.yaml ->
    extraction_queue_family_priority`` (invariant 7): programme-yielding
    families are mined before institution-level ones so a bounded `--limit`
    cannot starve the only producer of `programme_name` claims. Families not
    listed (including NULL) sort last; ``s.id`` breaks ties deterministically,
    and ``prefer_unprocessed`` still puts never-extracted snapshots first.
    Family values are bound as query parameters, never interpolated SQL.
    """
    from fmd.config import get_registry

    priority = list(get_registry().plan.extraction_queue_family_priority)
    family = (
        "COALESCE((SELECT d.extraction_family FROM documents d WHERE d.id = s.document_id), '')"
    )
    whens = " ".join(f"WHEN %s THEN {rank}" for rank, _ in enumerate(priority))
    family_rank = f"(CASE {family} {whens} ELSE {len(priority)} END)"
    prefix = (
        "(EXISTS (SELECT 1 FROM extractions x2 WHERE x2.snapshot_id = s.id)), "
        if prefer_unprocessed
        else ""
    )
    return f" ORDER BY {prefix}{family_rank}, s.id", priority


class SnapshotsRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def create(self, snapshot: SnapshotCreate) -> SnapshotRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO snapshots
                    (document_id, sha256, bytes_path, fetched_at, fetcher_tier,
                     content_type, headers_json, text_sha256, dedupe_basis)
                VALUES (%s, %s, %s, COALESCE(%s, now()), %s, %s, %s, %s, %s)
                ON CONFLICT (document_id, sha256) DO UPDATE SET
                    bytes_path = EXCLUDED.bytes_path,
                    text_sha256 = COALESCE(EXCLUDED.text_sha256, snapshots.text_sha256),
                    dedupe_basis = COALESCE(EXCLUDED.dedupe_basis, snapshots.dedupe_basis)
                RETURNING *
                """,
                (
                    snapshot.document_id,
                    snapshot.sha256,
                    snapshot.bytes_path,
                    snapshot.fetched_at,
                    snapshot.fetcher_tier,
                    snapshot.content_type,
                    _json(snapshot.headers),
                    snapshot.text_sha256,
                    snapshot.dedupe_basis,
                ),
            ).fetchone()
        assert row is not None
        return _snapshot(row)

    def get(self, snapshot_id: int) -> SnapshotRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM snapshots WHERE id = %s", (snapshot_id,)).fetchone()
        return _snapshot(row) if row else None

    def latest_for_document(self, document_id: int) -> SnapshotRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM snapshots WHERE document_id = %s "
                "ORDER BY fetched_at DESC, id DESC LIMIT 1",
                (document_id,),
            ).fetchone()
        return _snapshot(row) if row else None

    def find_by_sha256(
        self,
        sha256: str,
        *,
        exclude_document_id: int | None = None,
        evidence_only: bool = False,
    ) -> SnapshotRecord | None:
        """Earliest snapshot holding these exact bytes, optionally excluding one document.

        Exact bytes are one document whatever the URL: the crawler uses this to
        link a second URL to the canonical owner instead of storing an
        independent document. Ordering by id makes the canonical stable.
        ``evidence_only`` keeps an inventory/navigation row from shadowing
        evidence bytes (the same rule ``duplicate_canonical`` applies).
        """
        sql = "SELECT s.* FROM snapshots s"
        params: list[Any] = []
        if evidence_only:
            sql += " JOIN documents d ON d.id = s.document_id"
        sql += " WHERE s.sha256 = %s"
        params.append(sha256)
        if evidence_only:
            sql += " AND COALESCE(d.role, 'evidence') = 'evidence'"
        if exclude_document_id is not None:
            sql += " AND s.document_id <> %s"
            params.append(int(exclude_document_id))
        sql += " ORDER BY s.id LIMIT 1"
        with self.db.connection() as conn:
            row = conn.execute(sql, tuple(params)).fetchone()
        return _snapshot(row) if row else None

    def list_for_document(self, document_id: int) -> list[SnapshotRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM snapshots WHERE document_id = %s ORDER BY fetched_at DESC",
                (document_id,),
            ).fetchall()
        return [_snapshot(row) for row in rows]

    def list_without_extraction(
        self,
        tool_version: str | None = None,
        limit: int = 100,
        *,
        prompt_versions: Sequence[str] | None = None,
        model: str | None = None,
        prefer_unprocessed: bool = False,
        derivation_version: str | None = None,
        schema_versions: Sequence[str] | None = None,
    ) -> list[SnapshotRecord]:
        """Snapshots with no extraction matching the resume key.

        The resume key is ``(tool_version, prompt_version, model,
        schema_version, derivation_version)``: every field the caller
        provides must match for an extraction to count as "done", so a
        snapshot extracted with a different prompt, model, schema or
        derivation is still pending (the extractor's ``_already_extracted``
        applies the same rule).
        ``prompt_versions`` is a set because the prompt is chosen per document
        family. Passing every field as ``None`` returns every snapshot
        (``extract --force``), still in a stable order.

        ``prefer_unprocessed`` puts snapshots with at least one extraction
        behind never-extracted ones: ``--force`` then mines fresh documents
        first instead of re-running the same oldest ids forever. Both queues
        share :func:`_queue_order`'s registry family priority, then ``s.id``.
        """
        sql = "SELECT * FROM snapshots s"
        params: list[Any] = []
        clause, clause_params = _resume_key_clause(
            tool_version=tool_version,
            prompt_versions=prompt_versions,
            model=model,
            snapshot_alias="s",
            derivation_version=derivation_version,
            schema_versions=schema_versions,
        )
        if clause:
            sql += " WHERE " + clause
            params.extend(clause_params)
        order_sql, order_params = _queue_order(prefer_unprocessed)
        sql += order_sql
        params.extend(order_params)
        sql += " LIMIT %s"
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [_snapshot(row) for row in rows]

    def list_extractable(
        self,
        tool_version: str | None = None,
        limit: int = 100,
        *,
        prompt_versions: Sequence[str] | None = None,
        model: str | None = None,
        prefer_unprocessed: bool = False,
        derivation_version: str | None = None,
        schema_versions: Sequence[str] | None = None,
    ) -> list[SnapshotRecord]:
        """Snapshots whose document is linked: family + entity in columns.

        This is the single extractability predicate shared with the drain probe
        (:meth:`fmd.orchestrate.pipeline.probe_pending_work`) and the planner's
        ``linked`` state. Crawl-era rows with ``plan_state IS NULL`` but a
        family + entity are treated as linked; ``needs_review``, ``abstained``
        (including MLT/relevance refusals — answered, not dropped) and
        ``planned`` are never extracted against an undecided entity. The resume
        key, ``prefer_unprocessed`` and registry family-priority ordering are
        :meth:`list_without_extraction`'s.

        Retry semantics (migration 0015): a parked acquisition failure, an
        unsettled plan or an incomplete chunked extraction is retried when its
        backoff is due and its bounded budget is not exhausted; a row at its
        bound, or settled ``terminal``, is not work and never keeps the drain
        probe alive. An extraction with failed or uncovered windows is *not*
        done just because a row exists at the resume key: the latest row's
        ``chunking`` summary decides, so a partial extraction auto-resumes
        instead of waiting for ``--force``.
        """
        sql = (
            "SELECT s.* FROM snapshots s"
            " JOIN documents d ON d.id = s.document_id"
            " WHERE d.role = 'evidence'"
            " AND d.extraction_family IS NOT NULL AND d.entity_id IS NOT NULL"
            # One extractability predicate: only `linked` decisions are work.
            # Crawl-era rows with NULL plan_state but a family+entity are
            # treated as linked; `needs_review`, `abstained` (including MLT /
            # relevance refusals, which are answers, not dropped rows) and
            # `planned` are never extracted.
            " AND (d.plan_state = 'linked' OR d.plan_state IS NULL)"
            # A byte-identical alias shares its canonical's family/entity but is
            # never extracted: the canonical document owns those bytes.
            " AND (d.plan_reason IS NULL OR d.plan_reason NOT LIKE %s)"
        )
        params: list[Any] = [f"{_duplicate_reason_prefix()}%"]
        if tool_version is not None:
            sql += (
                # Retry gates: a subject backing off, at its bound or settled
                # is not work this cycle can do (and a settled row is never
                # work again). "No row" = never failed = due now.
                # Acquisition retry gate.
                " AND NOT EXISTS (SELECT 1 FROM retry_state r"
                "   WHERE r.subject_kind = 'document' AND r.subject_id = d.id"
                "   AND r.stage = 'acquire'"
                "   AND (r.terminal OR r.next_retry_at > now()"
                "        OR r.attempts >= r.max_attempts))"
                # Planning retry gate: an unsettled plan is not extraction
                # work either - its family/entity may still move, and a spent
                # plan row must not keep the drain probe alive forever.
                " AND NOT EXISTS (SELECT 1 FROM retry_state r"
                "   WHERE r.subject_kind = 'document' AND r.subject_id = d.id"
                "   AND r.stage = 'plan'"
                "   AND (r.terminal OR r.next_retry_at > now()"
                "        OR r.attempts >= r.max_attempts))"
                # Extraction retry gate: same shape for failed chunk windows.
                " AND NOT EXISTS (SELECT 1 FROM retry_state r"
                "   WHERE r.subject_kind = 'snapshot' AND r.subject_id = s.id"
                "   AND r.stage = 'extract'"
                "   AND (r.terminal OR r.next_retry_at > now()"
                "        OR r.attempts >= r.max_attempts))"
            )
        clause, clause_params = _resume_key_clause(
            tool_version=tool_version,
            prompt_versions=prompt_versions,
            model=model,
            snapshot_alias="s",
            resume_partial=True,
            derivation_version=derivation_version,
            schema_versions=schema_versions,
        )
        if clause:
            sql += " AND " + clause
            params.extend(clause_params)
        order_sql, order_params = _queue_order(prefer_unprocessed)
        sql += order_sql
        params.extend(order_params)
        sql += " LIMIT %s"
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [_snapshot(row) for row in rows]

    # ------------------------------------------------------------------ retries
    def record_retry(
        self,
        snapshot_id: int,
        *,
        stage: RetryStage,
        reason: str | None,
        max_attempts: int,
        backoff_s: int,
        max_backoff_s: int,
    ) -> RetryStateRecord:
        """Record one failed chunk-window pass; schedules the next attempt."""
        with self.db.connection() as conn:
            row = _record_retry(
                conn,
                subject_kind="snapshot",
                subject_id=snapshot_id,
                stage=stage,
                reason=reason,
                max_attempts=max_attempts,
                backoff_s=backoff_s,
                max_backoff_s=max_backoff_s,
            )
        return RetryStateRecord.model_validate(row)

    def clear_retry(self, snapshot_id: int, *, stage: RetryStage) -> int:
        with self.db.connection() as conn:
            return _clear_retry(conn, subject_kind="snapshot", subject_id=snapshot_id, stage=stage)

    def get_retry(self, snapshot_id: int, *, stage: RetryStage) -> RetryStateRecord | None:
        with self.db.connection() as conn:
            row = _get_retry(conn, subject_kind="snapshot", subject_id=snapshot_id, stage=stage)
        return RetryStateRecord.model_validate(row) if row else None


class ExtractionsRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def create(self, extraction: ExtractionCreate) -> ExtractionRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO extractions
                    (snapshot_id, tool, tool_version, model, prompt_version, schema_name,
                     schema_version, page_range, text, structure_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    extraction.snapshot_id,
                    extraction.tool,
                    extraction.tool_version,
                    extraction.model,
                    extraction.prompt_version,
                    extraction.schema_name,
                    extraction.schema_version,
                    extraction.page_range,
                    extraction.text,
                    _json(extraction.structure),
                ),
            ).fetchone()
        assert row is not None
        return _extraction(row)

    def get(self, extraction_id: int) -> ExtractionRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM extractions WHERE id = %s", (extraction_id,)
            ).fetchone()
        return _extraction(row) if row else None

    def list_for_snapshot(self, snapshot_id: int) -> list[ExtractionRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM extractions WHERE snapshot_id = %s ORDER BY id",
                (snapshot_id,),
            ).fetchall()
        return [_extraction(row) for row in rows]


class SectionsRepo:
    """The document section tree (W8 section-structure, migration 0009).

    Sections are derived structure, never evidence: a write replaces the
    document's whole tree in one transaction (delete + insert keyed by the
    stable ``node_key``), so a re-extraction can never leave a stale tree or a
    half-updated one. Lookups use the (document_id, char_start, level DESC)
    index plus a parent_id walk — never a linear scan per claim.
    """

    def __init__(self, database: Database) -> None:
        self.db = database

    def replace_for_document(self, tree: SectionTreeWrite) -> int:
        """Write the document's tree wholesale; returns the node count."""
        with self.db.connection() as conn:
            conn.execute(
                "DELETE FROM document_sections WHERE document_id = %s",
                (tree.document_id,),
            )
            id_by_key: dict[int, int] = {}
            for node in tree.nodes:
                parent_id = id_by_key.get(node.parent_key) if node.parent_key else None
                if node.parent_key is not None and parent_id is None:
                    raise DatabaseError(
                        f"section node {node.node_key} references parent_key "
                        f"{node.parent_key} which is not already written"
                    )
                row = conn.execute(
                    """
                    INSERT INTO document_sections
                        (document_id, parent_id, node_key, level, title,
                         char_start, char_end, heading_char_start, heading_char_end,
                         page_no, bbox_json, extractor, extractor_version)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        tree.document_id,
                        parent_id,
                        node.node_key,
                        node.level,
                        node.title,
                        node.char_start,
                        node.char_end,
                        node.heading_char_start,
                        node.heading_char_end,
                        node.page_no,
                        _json(list(node.bbox) if node.bbox is not None else None),
                        tree.extractor,
                        tree.extractor_version,
                    ),
                ).fetchone()
                assert row is not None
                id_by_key[node.node_key] = int(row["id"])
        return len(tree.nodes)

    def delete_for_document(self, document_id: int) -> int:
        with self.db.connection() as conn:
            rows = conn.execute(
                "DELETE FROM document_sections WHERE document_id = %s RETURNING id",
                (document_id,),
            ).fetchall()
        return len(rows)

    def list_for_document(self, document_id: int) -> list[SectionNodeRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM document_sections WHERE document_id = %s ORDER BY node_key",
                (document_id,),
            ).fetchall()
        return [_section_node(row) for row in rows]

    def breadcrumb(self, document_id: int, char_start: int, char_end: int) -> dict[str, Any] | None:
        """Deepest section containing ``[char_start, char_end)`` + its chain.

        One indexed query: the anchor picks the narrowest containing node
        (deepest level first), the recursive part walks ``parent_id`` to the
        root. Returns ``{"node": SectionNodeRecord, "breadcrumb": [titles]}``
        or ``None`` when no section contains the span.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                WITH RECURSIVE chain AS (
                    (SELECT * FROM document_sections
                      WHERE document_id = %s
                        AND char_start <= %s AND char_end >= %s
                      ORDER BY level DESC, char_start DESC
                      LIMIT 1)
                  UNION ALL
                    SELECT s.* FROM document_sections s
                    JOIN chain c ON s.id = c.parent_id
                )
                SELECT * FROM chain ORDER BY level ASC
                """,
                (document_id, char_start, char_end),
            ).fetchall()
        if not rows:
            return None
        nodes = [_section_node(row) for row in rows]
        return {"node": nodes[-1], "breadcrumb": [node.title for node in nodes]}


def _derivation_is_stale(stamp: str | None, current: str) -> bool:
    """True when an extraction's derivation stamp predates ``current``.

    An unstamped legacy row is stale exactly once (the resume-key convention):
    it was derived before stamping existed, so the current derivation must not
    leave its claims live. Numeric stamps compare numerically ("10" > "9").
    """
    if stamp is None:
        return True
    stamp = str(stamp)
    if stamp.isdigit() and current.isdigit():
        return int(stamp) < int(current)
    return stamp < current


class ClaimsRepo:
    def __init__(self, database: Database) -> None:
        self.db = database
        #: Claims the most recent ``supersede_previous`` call retired with
        #: no same-predicate successor (derivation v10). Read by the
        #: extract pipeline for the ``superseded_without_successor``
        #: stage counter; reset at the start of every call.
        self.last_superseded_without_successor: int = 0

    def create(self, claim: ClaimCreate) -> ClaimRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO claims
                    (extraction_id, entity_id, predicate, value_json, unit, qualifier_json,
                     quote, char_start, char_end, confidence, observed_at, method)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    claim.extraction_id,
                    claim.entity_id,
                    claim.predicate,
                    _json(claim.value),
                    claim.unit,
                    _json(claim.qualifier),
                    claim.quote,
                    claim.char_start,
                    claim.char_end,
                    claim.confidence,
                    claim.observed_at,
                    claim.method,
                ),
            ).fetchone()
        assert row is not None
        return _claim(row)

    def get(self, claim_id: int) -> ClaimRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM claims WHERE id = %s", (claim_id,)).fetchone()
        return _claim(row) if row else None

    def list_for_extraction(self, extraction_id: int) -> list[ClaimRecord]:
        """Every claim one extraction produced (append-only rows, id order).

        The focused re-ask path reads it before writing: a reused extraction
        must not receive a second copy of a fact it already holds.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM claims WHERE extraction_id = %s ORDER BY id",
                (extraction_id,),
            ).fetchall()
        return [_claim(row) for row in rows]

    # -------------------------------------------------------------- verification
    def record_verification(
        self,
        claim_id: int,
        verification: ClaimVerification,
    ) -> ClaimRecord:
        """Write only the verification columns; claim content stays immutable.

        Raises ``ValueError`` for a missing claim so a verifier cannot believe it
        recorded a judgement that was never stored.

        Audit-trail preservation (verify-phase2 Fix 4): the prior notes'
        sweep fields (``swept_from_*`` prior-verdict snapshot keys and
        ``swept_at``) are MERGED into the new notes when the new verdict
        does not itself carry them — a re-verdict must never destroy the
        sweep record that explains why the claim was re-judged.
        """
        notes = dict(verification.notes or {})
        with self.db.connection() as conn:
            prior = conn.execute(
                "SELECT verification_notes FROM claims WHERE id = %s", (claim_id,)
            ).fetchone()
            prior_notes = prior["verification_notes"] if prior is not None else None
            if isinstance(prior_notes, dict):
                for key, value in prior_notes.items():
                    if str(key).startswith("swept_") and key not in notes:
                        notes[key] = value
            row = conn.execute(
                """
                UPDATE claims SET
                    verification_status = %s,
                    verified_by = %s,
                    verified_at = COALESCE(%s, now()),
                    verification_notes = %s
                WHERE id = %s
                RETURNING *
                """,
                (
                    verification.status,
                    verification.verified_by,
                    verification.verified_at,
                    _json(notes),
                    claim_id,
                ),
            ).fetchone()
        if row is None:
            raise ValueError(f"claim {claim_id} does not exist")
        return _claim(row)

    def verification_history(self, claim_id: int) -> list[dict[str, Any]]:
        """Every verification verdict change for a claim, oldest first.

        Written by the migration 0038 trigger in the same transaction as the
        UPDATE, so every write path (single verdict, batch, stale-verification
        sweep) leaves an append-only audit record.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM claim_verifications WHERE claim_id = %s ORDER BY id",
                (claim_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_verifications(
        self, items: Iterable[tuple[int, ClaimVerification]]
    ) -> list[ClaimRecord]:
        """Persist a batch in the given order; one statement per claim."""
        return [
            self.record_verification(claim_id, verification) for claim_id, verification in items
        ]

    def list_verification_rejected_between(
        self, start: datetime, end: datetime
    ) -> list[ClaimEvidence]:
        """Verifier-rejected claims with ``verified_at`` inside ``[start, end]``.

        The run-window join the QS incident builder needs: one row per claim,
        joined to its snapshot sha/url so each verifier rejection becomes a
        sha-stamped incident offline. Superseded rows are included — the
        record is what the verifier did inside the window, whatever later
        supersession did to the claim's liveness.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT c.*, d.url, s.fetched_at, s.sha256, s.id AS snapshot_id, "
                "s.document_id AS document_id, s.fetcher_tier "
                "FROM claims c "
                "JOIN extractions x ON x.id = c.extraction_id "
                "JOIN snapshots s ON s.id = x.snapshot_id "
                "JOIN documents d ON d.id = s.document_id "
                "WHERE c.verification_status = 'rejected' "
                "AND c.verified_at >= %s AND c.verified_at <= %s "
                "ORDER BY c.id",
                (start, end),
            ).fetchall()
        return [
            ClaimEvidence(
                **_claim(row).model_dump(),
                url=row["url"],
                fetched_at=row["fetched_at"],
                sha256=row["sha256"],
                snapshot_id=row["snapshot_id"],
                document_id=row["document_id"],
                fetcher_tier=row.get("fetcher_tier"),
            )
            for row in rows
        ]

    def list_unverified(self, limit: int | None = None) -> list[ClaimRecord]:
        """Pending verification queue, oldest first (deterministic).

        ``limit=None`` drains the whole queue; callers may pass the verify
        policy's ``max_claims_per_run`` to bound intake. There is no hardcoded
        truncation here (a 500-claim default silently left larger backlogs
        unverified while the policy cap was 10,000).

        A claim the recognition reconciler asked a human to adjudicate is not
        pending verification: re-verifying it cannot resolve the contradiction
        between claims and would overwrite the review request every cycle.
        """
        sql = f"SELECT * FROM claims {_PENDING_VERIFICATION_WHERE} ORDER BY id"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT %s"
            params = (limit,)
        with self.db.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_claim(row) for row in rows]

    def count_unverified(self) -> int:
        """Count claims still pending verification (same predicate as the queue)."""
        with self.db.connection() as conn:
            row = conn.execute(
                f"SELECT count(*) AS n FROM claims {_PENDING_VERIFICATION_WHERE}",
            ).fetchone()
        return int(row["n"])

    def reset_stale_verifications(self, before_version: str) -> int:
        """Sweep live verdicts older than ``before_version`` back to unverified.

        Verify-phase1 Fix 5: claims are append-only evidence, but the
        verification columns are the mutable verdict layer — resetting a
        verdict never touches claim content and never resurrects a
        superseded claim (live rows only: ``superseded_by IS NULL`` and
        not retired). Structured-inventory verdicts
        (``verification_notes.verifier='structured_inventory'``) are
        excluded — their ``structured_version`` stamp opts them into a
        future sweep explicitly; recognition-review rows are excluded
        like the pending queue. Unstamped non-structured verdicts count
        as older than any versioned policy. The previous policy version
        is kept on the notes (``swept_from_policy_version``) so the reset
        stays reconstructable. Returns the number reset.
        """
        from fmd.verify.policy import policy_version_number

        threshold = policy_version_number(before_version)
        if threshold is None:
            raise ValueError(
                f"sweep threshold must end in a version number, got {before_version!r}"
            )
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                UPDATE claims SET
                    verification_status = 'unverified',
                    verified_by = NULL,
                    verified_at = NULL,
                    verification_notes = COALESCE(verification_notes, '{}'::jsonb)
                        || jsonb_build_object(
                            'swept_from_policy_version',
                            COALESCE(verification_notes->>'policy_version', 'unstamped'),
                            'swept_from_status', verification_status,
                            'swept_from_verdict', verification_notes->>'verdict',
                            'swept_from_reason', verification_notes->>'reason',
                            'swept_from_prompt_version',
                            verification_notes->>'prompt_version',
                            'swept_at',
                            to_char(now() AT TIME ZONE 'utc',
                                    'YYYY-MM-DD"T"HH24:MI:SS"Z"'))
                WHERE superseded_by IS NULL
                  AND retired_at IS NULL
                  AND verification_status <> 'unverified'
                  AND COALESCE(verification_notes->>'verifier', '') <> 'structured_inventory'
                  AND NOT ("""
                + _RECOGNITION_REVIEW_SQL
                + """)
                  AND (
                      verification_notes->>'policy_version' IS NULL
                      OR COALESCE(
                          substring(verification_notes->>'policy_version' from '([0-9]+)$')::int,
                          -1) < %s
                  )
                RETURNING id
                """,
                (threshold,),
            ).fetchall()
        return len(rows)

    def list_review_queue(self, limit: int = 100) -> list[ClaimRecord]:
        """Claims a human should look at: rejected, then still-unverified.

        A supported claim carrying a pending recognition-review request also
        queues: its content is verified but a human must still pick between
        contradicting recognition claims.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM claims WHERE superseded_by IS NULL AND retired_at IS NULL "
                "AND (verification_status <> 'supported' "
                f"OR {_RECOGNITION_REVIEW_SQL}) "
                "ORDER BY CASE verification_status WHEN 'rejected' THEN 0 ELSE 1 END, id "
                "LIMIT %s",
                (limit,),
            ).fetchall()
        return [_claim(row) for row in rows]

    def review_queue(self, limit: int = 100, offset: int = 0) -> ClaimReviewPage:
        """The human review queue (WS-G): lowest-confidence claims first.

        Everything not positively supported and not superseded queues —
        including machine-rejected rows, because a verifier can be wrong and
        the console is the only correction path — plus a supported claim the
        recognition reconciler flagged for adjudication (the marker lives in
        its verification notes). Pagination is keyed on the same ordering as
        the queue index (migration 0008) so pages are stable.
        """
        with self.db.connection() as conn:
            total = conn.execute(
                "SELECT count(*) AS n FROM claims WHERE superseded_by IS NULL "
                "AND retired_at IS NULL "
                "AND (verification_status <> 'supported' "
                f"OR {_RECOGNITION_REVIEW_SQL})"
            ).fetchone()
            rows = conn.execute(
                "SELECT * FROM claims WHERE superseded_by IS NULL AND retired_at IS NULL "
                "AND (verification_status <> 'supported' "
                f"OR {_RECOGNITION_REVIEW_SQL}) "
                "ORDER BY confidence ASC, id ASC LIMIT %s OFFSET %s",
                (limit, offset),
            ).fetchall()
        return ClaimReviewPage(
            items=[_claim(row) for row in rows],
            total=int(total["n"]) if total else 0,
        )

    def evidence_with_provenance(self, claim_id: int) -> ClaimEvidence | None:
        """One claim joined to the snapshot that proves it (review console).

        The console shows the quote next to its URL, fetch time and hash; the
        chain is the same one :meth:`evidence_page` exposes, read for a single
        claim without scanning an entity.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT c.*, d.url, s.fetched_at, s.sha256, s.id AS snapshot_id, "
                "s.fetcher_tier "
                "FROM claims c "
                "JOIN extractions x ON x.id = c.extraction_id "
                "JOIN snapshots s ON s.id = x.snapshot_id "
                "JOIN documents d ON d.id = s.document_id "
                "WHERE c.id = %s",
                (claim_id,),
            ).fetchone()
        if row is None:
            return None
        return ClaimEvidence(
            **_claim(row).model_dump(),
            url=row["url"],
            fetched_at=row["fetched_at"],
            sha256=row["sha256"],
            snapshot_id=row["snapshot_id"],
            fetcher_tier=row.get("fetcher_tier"),
        )

    def list_for_entity(
        self,
        entity_id: int,
        predicate: str | None = None,
        include_superseded: bool = False,
        limit: int = 500,
        offset: int = 0,
    ) -> list[ClaimRecord]:
        conditions = ["entity_id = %s"]
        params: list[Any] = [entity_id]
        if predicate is not None:
            conditions.append("predicate = %s")
            params.append(predicate)
        if not include_superseded:
            conditions.append("superseded_by IS NULL AND retired_at IS NULL")
        params.extend([limit, offset])
        sql = (
            "SELECT * FROM claims WHERE "
            + " AND ".join(conditions)
            + " ORDER BY observed_at DESC NULLS LAST, id DESC LIMIT %s OFFSET %s"
        )
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [_claim(row) for row in rows]

    def list_publishable_for_entity(
        self,
        entity_id: int,
        predicate: str | None = None,
        limit: int = 500,
        offset: int = 0,
    ) -> list[ClaimRecord]:
        """The publishable claims for one entity: the score-stage boundary.

        The score stage loads its inputs through this accessor (ARCH-02):
        only positively verified (``verification_status = 'supported'``),
        non-modelled (``method <> 'modelled'``), live claims
        (``superseded_by IS NULL AND retired_at IS NULL``) are returned, so
        a modelled estimate, a rejected claim, or a dead claim can never
        move a score. It matches the column-based rule in
        ``fmd.score.evidence.publishable_exclusion_reason`` (whose
        ``supersedes``-qualifier retirement is raw-path only; DB
        supersession is column-based). ``list_for_entity`` remains the
        general/audit read and is still what the API/CLI load through
        pending their Wave-2 migration — those paths are protected by the
        ClaimIndex boundary, not by this accessor (patch-review m1).
        """
        conditions = [
            "entity_id = %s",
            "verification_status = 'supported'",
            "method <> 'modelled'",
            "superseded_by IS NULL AND retired_at IS NULL",
        ]
        params: list[Any] = [entity_id]
        if predicate is not None:
            conditions.append("predicate = %s")
            params.append(predicate)
        params.extend([limit, offset])
        sql = (
            "SELECT * FROM claims WHERE "
            + " AND ".join(conditions)
            + " ORDER BY observed_at DESC NULLS LAST, id DESC LIMIT %s OFFSET %s"
        )
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [_claim(row) for row in rows]

    def list_excluded_for_entity(
        self,
        entity_id: int,
        limit: int = 500,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Exclusion summaries for one entity's non-publishable claims (M1).

        The complement of :meth:`list_publishable_for_entity`: every claim
        the publishable predicate keeps out, with the short-code reason
        computed in SQL in the same priority order as
        ``publishable_exclusion_reason`` (superseded → retired → modelled
        → verification). Lightweight audit summaries only
        (``claim_id``/``predicate``/``verification_status``/``reason``) —
        values never leave the DB on this path. The score stage counts
        these by reason and carries them into ``result.excluded_claims``,
        restoring the exclusion observability the publishable-only load
        removed, without loading inadmissible rows as score inputs.
        Capped at ``limit`` like the publishable load (id order).
        """
        sql = """
            SELECT
                id AS claim_id,
                predicate,
                verification_status,
                CASE
                    WHEN superseded_by IS NOT NULL THEN 'superseded_claim'
                    WHEN retired_at IS NOT NULL THEN 'retired_claim'
                    WHEN lower(method) = 'modelled' THEN 'modelled_claim'
                    WHEN verification_status = 'rejected' THEN 'verification_rejected'
                    WHEN verification_status IS NULL
                         OR verification_status = 'unverified'
                        THEN 'verification_unverified'
                    ELSE 'verification_' || regexp_replace(
                        lower(verification_status), '[^a-z0-9_]', '_', 'g')
                END AS reason
            FROM claims
            WHERE entity_id = %s
              AND NOT (verification_status = 'supported'
                       AND method <> 'modelled'
                       AND superseded_by IS NULL AND retired_at IS NULL)
            ORDER BY id
            LIMIT %s OFFSET %s
        """
        with self.db.connection() as conn:
            rows = conn.execute(sql, (entity_id, limit, offset)).fetchall()
        return [dict(row) for row in rows]

    def duplicate_entity_ids(self, predicate: str) -> list[int]:
        """Entities holding more than one current claim for ``predicate``.

        Deterministic (entity id ascending). The caller decides whether the
        rows are really comparable: e.g. only inventory-sourced recognition
        claims are reconciled, while a free-text claim from another source is
        left alone.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT entity_id FROM claims "
                "WHERE predicate = %s AND superseded_by IS NULL AND retired_at IS NULL "
                "GROUP BY entity_id HAVING count(*) > 1 ORDER BY entity_id",
                (predicate,),
            ).fetchall()
        return [int(row["entity_id"]) for row in rows]

    def evidence_page(
        self,
        entity_id: int,
        predicate: str | None = None,
        limit: int = 50,
        offset: int = 0,
        *,
        partition: str = "all",
    ) -> ClaimEvidencePage:
        """Claims joined to the snapshot URL/timestamp/hash that proves them.

        ``partition`` (additive, default ``"all"`` keeps the historical
        behaviour): ``"publishable"`` keeps only supported non-modelled live
        claims — the user-evidence boundary; ``"modelled"`` keeps live
        modelled claims that were not rejected, for the separate modelled
        partition. Any other value is a programming error, never a filter
        silently widened back to ``"all"``.
        """
        if partition not in {"all", "publishable", "modelled"}:
            raise ValueError(f"unknown evidence partition: {partition!r}")
        conditions = ["c.entity_id = %s", "c.superseded_by IS NULL AND c.retired_at IS NULL"]
        if partition == "publishable":
            conditions.append("c.verification_status = 'supported'")
            conditions.append("lower(c.method) <> 'modelled'")
        elif partition == "modelled":
            conditions.append("lower(c.method) = 'modelled'")
            conditions.append("c.verification_status <> 'rejected'")
        params: list[Any] = [entity_id]
        if predicate is not None:
            conditions.append("c.predicate = %s")
            params.append(predicate)
        where = " AND ".join(conditions)
        count_sql = f"SELECT count(*) AS n FROM claims c WHERE {where}"  # noqa: S608
        page_sql = (
            "SELECT c.*, d.url, s.fetched_at, s.sha256, s.id AS snapshot_id, s.fetcher_tier "
            "FROM claims c "
            "JOIN extractions x ON x.id = c.extraction_id "
            "JOIN snapshots s ON s.id = x.snapshot_id "
            "JOIN documents d ON d.id = s.document_id "
            f"WHERE {where} "
            "ORDER BY c.observed_at DESC NULLS LAST, c.id DESC LIMIT %s OFFSET %s"
        )
        with self.db.connection() as conn:
            total_row = conn.execute(count_sql, tuple(params)).fetchone()
            rows = conn.execute(page_sql, (*params, limit, offset)).fetchall()
        items = [
            ClaimEvidence(
                **_claim(row).model_dump(),
                url=row["url"],
                fetched_at=row["fetched_at"],
                sha256=row["sha256"],
                snapshot_id=row["snapshot_id"],
                fetcher_tier=row.get("fetcher_tier"),
            )
            for row in rows
        ]
        return ClaimEvidencePage(items=items, total=int(total_row["n"]) if total_row else 0)

    def supersede(self, old_claim_id: int, new_claim_id: int) -> ClaimRecord:
        """Point the old row at its replacement (append-only retirement marker).

        Migration 0038 enforces immutability of claim content/identity; only
        verification columns, ``superseded_by`` and ``retired_at`` may change,
        and ``entity_id`` may move only with an attribution event.
        """
        if old_claim_id == new_claim_id:
            raise ValueError("a claim cannot supersede itself")
        with self.db.connection() as conn:
            new_row = conn.execute(
                "SELECT entity_id FROM claims WHERE id = %s", (new_claim_id,)
            ).fetchone()
            if new_row is None:
                raise ValueError(f"replacement claim {new_claim_id} does not exist")
            old_row = conn.execute(
                "SELECT entity_id FROM claims WHERE id = %s", (old_claim_id,)
            ).fetchone()
            if old_row is None:
                raise ValueError(f"claim {old_claim_id} does not exist")
            if old_row["entity_id"] != new_row["entity_id"]:
                raise ValueError("cannot supersede a claim for a different entity")
            row = conn.execute(
                """
                UPDATE claims SET superseded_by = %s
                WHERE id = %s AND superseded_by IS NULL AND retired_at IS NULL
                RETURNING *
                """,
                (new_claim_id, old_claim_id),
            ).fetchone()
            if row is None:
                raise ValueError(f"claim {old_claim_id} is already superseded")
        return _claim(row)

    def supersede_previous(
        self,
        snapshot_id: int,
        extraction_id: int,
        *,
        attempted_predicates: Iterable[str] | None = None,
        current_derivation_version: str | None = None,
    ) -> list[int]:
        """Retire older active claims of a snapshot in favour of a new extraction.

        Re-extracting a snapshot (``--force``, a prompt/model bump) appends a new
        extraction and new claims; without this the old claims stay active and
        the same fact exists in several unsuperseded copies. For every
        ``(entity, predicate)`` the new extraction produced, the previous active
        claims of the same snapshot are pointed at the first new claim for that
        key (invariant 8: append, link, never mutate a value).

        Attempted-field rule (derivation v6): when the caller names every
        predicate the new extraction ATTEMPTED (any outcome — resolved,
        abstained, ambiguous, unresolved, rejected) plus the current derivation
        version, prior active claims of attempted predicates from older
        extractions whose derivation stamp predates the current one are retired
        too, even when the new pass emitted no claim for that predicate. That is
        the claim-2346 shape: derivation v5 changed what the old span derives,
        the re-extraction stage-rejected the close as ambiguous, and the wrong
        predecessor stayed live-supported. ``superseded_by`` is a foreign key to
        ``claims(id)``, so a retired predecessor points at the first claim the
        superseding extraction minted for the same entity AND the same
        predicate (derivation v10: 26/73 batch pointers used to target a
        different predicate, making the FK trail lie about which claim
        replaced which). With no same-predicate successor the pointer stays
        NULL and the row retires via ``retired_at`` instead (migration
        0035) — a claim is active iff ``superseded_by IS NULL AND
        retired_at IS NULL`` — counted on
        ``last_superseded_without_successor`` for the run summary's
        ``superseded_without_successor`` stage counter. Fields the new
        extraction did not attempt keep their predecessors (the schema
        and family are unchanged by assumption; a family change attempts the new
        family's fields).

        Returns the ids of the claims that were superseded, so the run summary
        can report the count instead of hiding the rewrite.
        """
        self.last_superseded_without_successor = 0
        attempted = sorted({str(p) for p in attempted_predicates or ()})
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                WITH fresh AS (
                    SELECT c.id, c.entity_id, c.predicate,
                           row_number() OVER (
                               PARTITION BY c.entity_id, c.predicate ORDER BY c.id
                           ) AS rn
                    FROM claims c
                    WHERE c.extraction_id = %s
                )
                UPDATE claims AS prev
                SET superseded_by = fresh.id
                FROM fresh, extractions x
                WHERE x.id = prev.extraction_id
                  AND x.snapshot_id = %s
                  AND prev.extraction_id <> %s
                  AND prev.superseded_by IS NULL AND prev.retired_at IS NULL
                  AND prev.entity_id = fresh.entity_id
                  AND prev.predicate = fresh.predicate
                  AND fresh.rn = 1
                RETURNING prev.id
                """,
                (extraction_id, snapshot_id, extraction_id),
            ).fetchall()
            superseded = [int(row["id"]) for row in rows]
            if attempted and current_derivation_version is not None:
                fresh_rows = conn.execute(
                    "SELECT id, entity_id, predicate FROM claims "
                    "WHERE extraction_id = %s ORDER BY id",
                    (extraction_id,),
                ).fetchall()
                candidates = conn.execute(
                    """
                    SELECT prev.id, prev.entity_id, prev.predicate,
                           x.structure_json->>'derivation_version' AS stamp
                    FROM claims prev
                    JOIN extractions x ON x.id = prev.extraction_id
                    WHERE x.snapshot_id = %s
                      AND prev.extraction_id <> %s
                      AND prev.superseded_by IS NULL AND prev.retired_at IS NULL
                      AND prev.predicate = ANY(%s)
                    ORDER BY prev.id
                    """,
                    (snapshot_id, extraction_id, attempted),
                ).fetchall()
                candidates = [
                    candidate
                    for candidate in candidates
                    if _derivation_is_stale(candidate["stamp"], current_derivation_version)
                ]
                for candidate in candidates:
                    successor = next(
                        (
                            int(fresh["id"])
                            for fresh in fresh_rows
                            if fresh["entity_id"] == candidate["entity_id"]
                            and fresh["predicate"] == candidate["predicate"]
                        ),
                        None,
                    )
                    if successor is not None:
                        updated = conn.execute(
                            "UPDATE claims SET superseded_by = %s "
                            "WHERE id = %s AND superseded_by IS NULL "
                            "AND retired_at IS NULL RETURNING id",
                            (successor, int(candidate["id"])),
                        ).fetchone()
                    else:
                        # No same-predicate successor: retire in place.
                        # superseded_by stays NULL (it is already nullable,
                        # 0001); retired_at is the marker every active-claim
                        # query now also requires to be NULL (0035).
                        updated = conn.execute(
                            "UPDATE claims SET retired_at = now() "
                            "WHERE id = %s AND superseded_by IS NULL "
                            "AND retired_at IS NULL RETURNING id",
                            (int(candidate["id"]),),
                        ).fetchone()
                        if updated is not None:
                            self.last_superseded_without_successor += 1
                    if updated is not None:
                        superseded.append(int(candidate["id"]))
        return superseded

    def correct_claim(
        self,
        old_claim_id: int,
        replacement: ClaimCreate,
        *,
        verified_by: str,
        notes: dict[str, Any] | None = None,
    ) -> tuple[ClaimRecord, ClaimRecord]:
        """Human correction (review console): INSERT the replacement, link, done.

        One connection, one transaction: either the replacement exists and the
        old row points at it, or neither happened — a half-corrected claim
        (orphan replacement, or a superseded row with no successor) would be
        exactly the kind of silent drift the console exists to prevent. The old
        row's content columns are never touched; only ``superseded_by`` and the
        verification columns are written, and the replacement is born
        ``supported`` with ``verified_by`` naming who decided.
        """
        if replacement.quote == "" or replacement.char_end <= replacement.char_start:
            raise ValueError("the replacement claim must carry a resolvable quote span")
        with self.db.connection() as conn:
            old_row = conn.execute(
                "SELECT entity_id FROM claims WHERE id = %s", (old_claim_id,)
            ).fetchone()
            if old_row is None:
                raise ValueError(f"claim {old_claim_id} does not exist")
            if old_row["entity_id"] != replacement.entity_id:
                raise ValueError("cannot supersede a claim for a different entity")
            new_row = conn.execute(
                """
                INSERT INTO claims
                    (extraction_id, entity_id, predicate, value_json, unit, qualifier_json,
                     quote, char_start, char_end, confidence, observed_at, method,
                     verification_status, verified_by, verified_at, verification_notes)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        'supported', %s, now(), %s)
                RETURNING *
                """,
                (
                    replacement.extraction_id,
                    replacement.entity_id,
                    replacement.predicate,
                    _json(replacement.value),
                    replacement.unit,
                    _json(replacement.qualifier),
                    replacement.quote,
                    replacement.char_start,
                    replacement.char_end,
                    replacement.confidence,
                    replacement.observed_at,
                    replacement.method,
                    verified_by,
                    _json(notes),
                ),
            ).fetchone()
            assert new_row is not None
            linked_row = conn.execute(
                """
                UPDATE claims SET superseded_by = %s
                WHERE id = %s AND superseded_by IS NULL AND retired_at IS NULL
                RETURNING *
                """,
                (new_row["id"], old_claim_id),
            ).fetchone()
            if linked_row is None:
                raise ValueError(f"claim {old_claim_id} is already superseded")
        return _claim(new_row), _claim(linked_row)

    def count_for_entity(self, entity_id: int, predicate: str | None = None) -> int:
        if predicate is None:
            sql = (
                "SELECT count(*) AS n FROM claims WHERE entity_id = %s "
                "AND superseded_by IS NULL AND retired_at IS NULL"
            )
            params: tuple[Any, ...] = (entity_id,)
        else:
            sql = (
                "SELECT count(*) AS n FROM claims WHERE entity_id = %s AND predicate = %s "
                "AND superseded_by IS NULL AND retired_at IS NULL"
            )
            params = (entity_id, predicate)
        with self.db.connection() as conn:
            row = conn.execute(sql, params).fetchone()
        return int(row["n"]) if row else 0

    def entity_ids_for_predicates(self, predicates: Iterable[str]) -> list[int]:
        """Entity ids carrying a live, supported claim for any predicate.

        Discovery targeting uses this for seat-matrix evidence that has not
        been materialised into a ``programmes`` row yet: the institution
        demonstrably runs a programme in our scope even if scoping has not run.
        """
        wanted = [str(predicate) for predicate in predicates if predicate]
        if not wanted:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT entity_id FROM claims "
                "WHERE predicate = ANY(%s) AND superseded_by IS NULL AND retired_at IS NULL "
                "AND verification_status = 'supported' AND method <> 'modelled' "
                "AND entity_id IS NOT NULL ORDER BY entity_id",
                (wanted,),
            ).fetchall()
        return [int(row["entity_id"]) for row in rows]

    def claims_hash(self, entity_id: int) -> str:
        """Deterministic hash of the live claims for one entity.

        Written to ``er_audit.claims_hash`` so a merge decision can be tied to
        the exact evidence visible when it was taken (mirrors ``scores``).
        ``verification_status`` is part of the payload, so a verifier flip
        changes the hash exactly as it does for score idempotency.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT predicate, value_json, unit, qualifier_json, quote, char_start,
                       char_end, confidence, method, observed_at, verification_status
                FROM claims
                WHERE entity_id = %s AND superseded_by IS NULL AND retired_at IS NULL
                ORDER BY id
                """,
                (entity_id,),
            ).fetchall()
        payload = [
            {
                "predicate": row["predicate"],
                "value": row["value_json"],
                "unit": row["unit"],
                "qualifier": row["qualifier_json"],
                "quote": row["quote"],
                "char_start": row["char_start"],
                "char_end": row["char_end"],
                "confidence": row["confidence"],
                "method": row["method"],
                "verification_status": row["verification_status"],
                "observed_at": row["observed_at"].isoformat()
                if row["observed_at"] is not None
                else None,
            }
            for row in rows
        ]
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class ProgrammesRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def create(self, programme: ProgrammeCreate) -> ProgrammeRecord:
        normalised = programme.normalised_name or _fallback_normalised_name(programme.name)
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO programmes
                    (institution_id, name, credential_level, duration_months,
                     internship_months, affiliated_university_id, recognition_status, seats,
                     medium, normalised_name, field_sources, needs_review, review_reasons,
                     source_family, in_scope, scope_reason, scope_tier, scope_evidence,
                     scope_model, scope_prompt_version, scope_cached, scope_decided_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    programme.institution_id,
                    programme.name,
                    programme.credential_level,
                    programme.duration_months,
                    programme.internship_months,
                    programme.affiliated_university_id,
                    programme.recognition_status,
                    programme.seats,
                    programme.medium,
                    normalised,
                    _json(programme.field_sources),
                    programme.needs_review,
                    _json(programme.review_reasons),
                    programme.source_family,
                    programme.in_scope,
                    programme.scope_reason,
                    programme.scope_tier,
                    _json(programme.scope_evidence),
                    programme.scope_model,
                    programme.scope_prompt_version,
                    programme.scope_cached,
                    programme.scope_decided_at,
                ),
            ).fetchone()
        assert row is not None
        return _programme(row)

    def upsert(self, programme: ProgrammeCreate) -> tuple[ProgrammeRecord, bool]:
        """Insert or refresh one (institution, normalised name) row.

        Refresh means *replace with the materialised draft*, including NULLs:
        an attribute whose claim disappeared must not linger. Returns
        ``(record, created)``. Deterministic and idempotent over the same
        evidence.
        """
        normalised = programme.normalised_name or _fallback_normalised_name(programme.name)
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO programmes
                    (institution_id, name, credential_level, duration_months,
                     internship_months, affiliated_university_id, recognition_status, seats,
                     medium, normalised_name, field_sources, needs_review, review_reasons,
                     source_family, in_scope, scope_reason, scope_tier, scope_evidence,
                     scope_model, scope_prompt_version, scope_cached, scope_decided_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (institution_id, normalised_name) DO UPDATE SET
                    name = EXCLUDED.name,
                    credential_level = EXCLUDED.credential_level,
                    duration_months = EXCLUDED.duration_months,
                    internship_months = EXCLUDED.internship_months,
                    affiliated_university_id = EXCLUDED.affiliated_university_id,
                    recognition_status = EXCLUDED.recognition_status,
                    seats = EXCLUDED.seats,
                    medium = EXCLUDED.medium,
                    field_sources = EXCLUDED.field_sources,
                    needs_review = EXCLUDED.needs_review,
                    review_reasons = EXCLUDED.review_reasons,
                    source_family = EXCLUDED.source_family,
                    in_scope = EXCLUDED.in_scope,
                    scope_reason = EXCLUDED.scope_reason,
                    scope_tier = EXCLUDED.scope_tier,
                    scope_evidence = EXCLUDED.scope_evidence,
                    scope_model = EXCLUDED.scope_model,
                    scope_prompt_version = EXCLUDED.scope_prompt_version,
                    scope_cached = EXCLUDED.scope_cached,
                    scope_decided_at = EXCLUDED.scope_decided_at
                RETURNING *, (xmax = 0) AS inserted
                """,
                (
                    programme.institution_id,
                    programme.name,
                    programme.credential_level,
                    programme.duration_months,
                    programme.internship_months,
                    programme.affiliated_university_id,
                    programme.recognition_status,
                    programme.seats,
                    programme.medium,
                    normalised,
                    _json(programme.field_sources),
                    programme.needs_review,
                    _json(programme.review_reasons),
                    programme.source_family,
                    programme.in_scope,
                    programme.scope_reason,
                    programme.scope_tier,
                    _json(programme.scope_evidence),
                    programme.scope_model,
                    programme.scope_prompt_version,
                    programme.scope_cached,
                    programme.scope_decided_at,
                ),
            ).fetchone()
        assert row is not None
        created = bool(row.pop("inserted", False))
        return _programme(row), created

    @staticmethod
    def _materialisation_claim_from_sql(inventory_evidence_predicates: Sequence[str]) -> str:
        """Shared FROM/WHERE for both the list and grouped streaming reads."""
        return """
                FROM claims c
                JOIN extractions x ON x.id = c.extraction_id
                JOIN snapshots s ON s.id = x.snapshot_id
                JOIN documents d ON d.id = s.document_id
                JOIN entities e ON e.id = c.entity_id
                WHERE c.verification_status = 'supported'
                  AND c.superseded_by IS NULL AND c.retired_at IS NULL
                  AND c.method <> 'modelled'
                  AND (
                      d.role = 'evidence'
                      OR (d.role = 'inventory' AND c.predicate = ANY(%s))
                  )
                  AND e.kind = 'institution'
        """

    _MATERIALISATION_CLAIM_COLUMNS = """
                SELECT c.id, c.entity_id, c.predicate, c.value_json AS value, c.unit,
                       c.qualifier_json AS qualifier, c.confidence, c.observed_at,
                       c.method, c.extraction_id, c.superseded_by, c.quote,
                       c.verification_status, d.role AS document_role,
                       x.snapshot_id, s.document_id,
                       d.extraction_family AS document_family,
                       x.structure_json ->> 'family' AS extraction_family
        """

    def iter_materialisation_claims(
        self,
        *,
        inventory_evidence_predicates: Sequence[str] = (),
        batch_size: int = 500,
    ) -> Iterator[tuple[int, list[dict[str, Any]]]]:
        """Yield ``(entity_id, claims)`` groups in SQL entity order, bounded.

        CR-66: no ``fetchall`` of the whole claims table into Python. The
        database orders and keyset-pages by ``(entity_id, id)`` so each fetch
        returns at most ``batch_size`` rows and Python holds one institution's
        claims at a time. Grouping by entity matches the per-institution
        folding in :mod:`fmd.ingest.materialise`.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        from_sql = self._materialisation_claim_from_sql(inventory_evidence_predicates)
        params: list[Any] = [list(inventory_evidence_predicates)]
        pending: list[dict[str, Any]] = []
        pending_entity: int | None = None
        last_entity = 0
        last_id = 0
        with self.db.connection() as conn:
            while True:
                rows = conn.execute(
                    self._MATERIALISATION_CLAIM_COLUMNS
                    + from_sql
                    + """
                      AND (c.entity_id, c.id) > (%s, %s)
                      ORDER BY c.entity_id, c.id
                      LIMIT %s
                    """,
                    (*params, last_entity, last_id, batch_size),
                ).fetchall()
                if not rows:
                    break
                for row in rows:
                    claim = dict(row)
                    entity_id = int(claim["entity_id"])
                    if pending_entity is not None and entity_id != pending_entity:
                        yield pending_entity, pending
                        pending = []
                    pending_entity = entity_id
                    pending.append(claim)
                    last_entity, last_id = entity_id, int(claim["id"])
                if len(rows) < batch_size:
                    break
        if pending_entity is not None:
            yield pending_entity, pending

    def materialisation_claims(
        self, *, inventory_evidence_predicates: Sequence[str] = ()
    ) -> list[dict[str, Any]]:
        """Evidence claims a programme may be materialised from.

        Only positively verified, unsuperseded, non-modelled claims whose
        entity is an institution, from a ``role='evidence'`` document.

        The evidence-role rule has one exemption, passed by the caller as
        ``inventory_evidence_predicates``: institution-scoped recognition
        predicates (UGC 2(f)/12(B), NAAC grade). A regulator directory (the UGC
        university inventory, the NAAC accreditation-status workbook) is
        stored as ``role='inventory'`` because it describes institutions
        rather than one programme, yet it is the *authoritative* source for an
        institution's recognition and every claim still carries an exact span
        in that row (invariant 3). Refusing those claims left 23 of 24
        programmes UNKNOWN while the regulator wording sat in the database.
        Navigation documents stay refused, and a non-recognition predicate on
        an inventory document stays refused: an index is not programme
        evidence.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                self._MATERIALISATION_CLAIM_COLUMNS
                + self._materialisation_claim_from_sql(inventory_evidence_predicates)
                + " ORDER BY c.id",
                (list(inventory_evidence_predicates),),
            ).fetchall()
        return [dict(row) for row in rows]

    def counts(self) -> dict[str, int]:
        """Programme totals used by a run summary (not by scoring)."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT count(*) AS total,
                       count(*) FILTER (WHERE needs_review) AS needs_review,
                       count(*) FILTER (WHERE duration_months IS NOT NULL) AS with_duration,
                       count(*) FILTER (WHERE internship_months IS NOT NULL) AS with_internship,
                       count(*) FILTER (WHERE seats IS NOT NULL) AS with_seats,
                       count(*) FILTER (WHERE recognition_status <> 'unknown') AS with_recognition
                FROM programmes
                """
            ).fetchone()
        return {key: int(value or 0) for key, value in dict(row).items()}

    def get(self, programme_id: int) -> ProgrammeRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM programmes WHERE id = %s", (programme_id,)).fetchone()
        return _programme(row) if row else None

    def get_by_key(self, institution_id: int, normalised_name: str) -> ProgrammeRecord | None:
        """The stored row for one (institution, ER-normalised name) key."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM programmes WHERE institution_id = %s AND normalised_name = %s",
                (institution_id, normalised_name),
            ).fetchone()
        return _programme(row) if row else None

    def evidence_for_programme(self, programme_id: int) -> list[ProgrammeFieldEvidence]:
        """Every ``field_sources`` entry joined to its claim, quote and page.

        One row per proving predicate, ordered by predicate key so the output
        is stable. This is the reviewer's audit path for
        ``fmd programmes inspect``: attribute -> claim id -> quote -> URL.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT fs.key AS predicate,
                       fs.value::bigint AS claim_id,
                       c.value_json AS value, c.unit, c.quote,
                       c.char_start, c.char_end, c.confidence,
                       c.verification_status,
                       x.page_range, d.url, s.fetched_at, s.sha256
                FROM programmes p
                CROSS JOIN LATERAL jsonb_each_text(p.field_sources) AS fs(key, value)
                LEFT JOIN claims c ON c.id = fs.value::bigint
                LEFT JOIN extractions x ON x.id = c.extraction_id
                LEFT JOIN snapshots s ON s.id = x.snapshot_id
                LEFT JOIN documents d ON d.id = s.document_id
                WHERE p.id = %s
                ORDER BY fs.key
                """,
                (programme_id,),
            ).fetchall()
        return [ProgrammeFieldEvidence(**dict(row)) for row in rows]

    def list_for_institution(self, institution_id: int) -> list[ProgrammeRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM programmes WHERE institution_id = %s ORDER BY id",
                (institution_id,),
            ).fetchall()
        return [_programme(row) for row in rows]

    def in_scope_institution_ids(self) -> list[int]:
        """Institution ids that already have an in-scope programme.

        Discovery targeting reads this to crawl institutions that demonstrably
        run a programme in our scope before the rest of the inventory.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT institution_id FROM programmes "
                "WHERE in_scope AND institution_id IS NOT NULL ORDER BY institution_id"
            ).fetchall()
        return [int(row["institution_id"]) for row in rows]

    def names_for_institution(self, institution_id: int) -> list[str]:
        """Every materialised programme name at one institution (id order).

        The planner's institution gate matches these against the MLT
        vocabulary: an institution whose only rows are nursing/pharmacy is not
        MLT-running even though it has programmes.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT name FROM programmes WHERE institution_id = %s ORDER BY id",
                (int(institution_id),),
            ).fetchall()
        return [str(row["name"]) for row in rows if row["name"]]

    def list_all(self) -> list[ProgrammeRecord]:
        """Every programme row, id order (requalification reads them all)."""
        with self.db.connection() as conn:
            rows = conn.execute("SELECT * FROM programmes ORDER BY id").fetchall()
        return [_programme(row) for row in rows]

    def update_scope(
        self,
        programme_id: int,
        *,
        in_scope: bool,
        scope_reason: str | None,
        scope_tier: str | None,
        scope_evidence: list[str],
        scope_model: str | None,
        scope_prompt_version: str | None,
        scope_cached: bool,
        needs_review: bool,
        review_reasons: list[str],
        scope_decided_at: datetime | None = None,
        normalised_name: str | None = None,
        name: str | None = None,
    ) -> ProgrammeRecord | None:
        """Persist one row's scoping outcome (materialise writes via upsert).

        Only scope, review and (when requalifying pre-W9 rows) grouping-key
        columns change here: materialised attributes and their
        ``field_sources`` are owned by the materialisation write path.
        ``normalised_name``/``name`` are the requalify rekey: a row grouped
        before the numbering-strip fix moves to its recomputed key (the merge
        step has already removed any row that holds the target key).
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE programmes SET
                    in_scope = %s,
                    scope_reason = %s,
                    scope_tier = %s,
                    scope_evidence = %s,
                    scope_model = %s,
                    scope_prompt_version = %s,
                    scope_cached = %s,
                    scope_decided_at = COALESCE(%s, now()),
                    needs_review = %s,
                    review_reasons = %s,
                    normalised_name = COALESCE(%s, normalised_name),
                    name = COALESCE(%s, name)
                WHERE id = %s
                RETURNING *
                """,
                (
                    in_scope,
                    scope_reason,
                    scope_tier,
                    _json(scope_evidence),
                    scope_model,
                    scope_prompt_version,
                    scope_cached,
                    scope_decided_at,
                    needs_review,
                    _json(review_reasons),
                    normalised_name,
                    name,
                    programme_id,
                ),
            ).fetchone()
        return _programme(row) if row else None

    def list(self, filters: ProgrammeFilter) -> list[ProgrammeRecord]:
        where, params = _programme_where(filters)
        params.extend([filters.limit, filters.offset])
        # The score queue wants entities with no score at all first: a row
        # that was never scored is the only kind guaranteed to do real work,
        # so a bounded consumer must see it before an unchanged head row.
        # Within a class the order is id, which is also the keyset key
        # (`after_id`), so pages stay contiguous while the consumer writes.
        order = " ORDER BY p.id"
        if filters.unscored_first:
            order = (
                " ORDER BY (NOT EXISTS (SELECT 1 FROM scores s"
                " WHERE s.entity_id = p.institution_id)) DESC, p.id"
            )
        sql = (
            "SELECT p.* FROM programmes p JOIN entities e ON e.id = p.institution_id"
            + where
            + order
            + " LIMIT %s OFFSET %s"
        )
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [_programme(row) for row in rows]

    def count(self, filters: ProgrammeFilter) -> int:
        where, params = _programme_where(filters)
        sql = (
            "SELECT count(*) AS n FROM programmes p JOIN entities e ON e.id = p.institution_id"
            + where
        )
        with self.db.connection() as conn:
            row = conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row else 0

    def count_rankable(self) -> int:
        """SQL total of the rankable set (ARCH-21/CR-14 true totals).

        Mirrors ``fmd.score.aggregate.is_scoreable``: ``in_scope`` absent
        (NULL, pre-W9 rows) counts as in scope, and a row awaiting review
        never ranks. The API reports this as the rankings/exclusions/rerun
        total instead of the length of whichever page it happened to load.
        """

        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT count(*) AS n FROM programmes p "
                "WHERE COALESCE(p.in_scope, true) AND NOT COALESCE(p.needs_review, false)"
            ).fetchone()
        return int(row["n"]) if row else 0

    def facets(self, filters: ProgrammeFilter) -> dict[str, dict[str, int]]:
        """Counts for filter chips; WS-F adds hard-filter exclusion histograms."""
        where, params = _programme_where(filters)
        base = " FROM programmes p JOIN entities e ON e.id = p.institution_id" + where
        facet_sql = {
            "credential_level": (
                "SELECT p.credential_level AS key, count(*) AS n"
                + base
                + " GROUP BY p.credential_level ORDER BY p.credential_level"
            ),
            "recognition_status": (
                "SELECT p.recognition_status AS key, count(*) AS n"
                + base
                + " GROUP BY p.recognition_status ORDER BY p.recognition_status"
            ),
            "state": (
                "SELECT e.state AS key, count(*) AS n" + base + " GROUP BY e.state ORDER BY e.state"
            ),
        }
        facets: dict[str, dict[str, int]] = {}
        with self.db.connection() as conn:
            for name, sql in facet_sql.items():
                rows = conn.execute(sql, tuple(params)).fetchall()
                facets[name] = {
                    (row["key"] if row["key"] is not None else "unknown"): int(row["n"])
                    for row in rows
                }
        return facets

    # ------------------------------------------------------------- scope (0010)

    def scope_decision_get(self, cache_key: str) -> ProgrammeScopeDecision | None:
        """The stored decision for one cache key (classifier cache or manual)."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM programme_scope_decisions WHERE cache_key = %s",
                (cache_key,),
            ).fetchone()
        return _scope_decision(row) if row else None

    def scope_decision_get_manual(
        self, normalised_name: str, institution_type: str | None
    ) -> ProgrammeScopeDecision | None:
        """The latest human decision for a name, across cache-key versions.

        A prompt or definition bump changes the cache key; the human verdict
        must not be lost with it (manual > semantic is the precedence).
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM programme_scope_decisions
                WHERE normalised_name = %s
                  AND institution_type IS NOT DISTINCT FROM %s
                  AND tier = 'manual'
                ORDER BY id DESC
                LIMIT 1
                """,
                (normalised_name, institution_type),
            ).fetchone()
        return _scope_decision(row) if row else None

    def scope_decision_attempts(self, normalised_name: str, institution_type: str | None) -> int:
        """Model calls already spent on a name, across cache-key versions.

        The bounded-attempt cap reads this before asking: an ``uncertain``
        answer survives every key version, so without the cross-version count
        a prompt bump would resurrect the endless retry.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(max(attempts), 0) AS n
                FROM programme_scope_decisions
                WHERE normalised_name = %s
                  AND institution_type IS NOT DISTINCT FROM %s
                  AND decided_by = 'classifier'
                """,
                (normalised_name, institution_type),
            ).fetchone()
        return int(row["n"]) if row else 0

    def scope_decision_put(
        self, decision: ProgrammeScopeDecisionCreate
    ) -> tuple[ProgrammeScopeDecision, bool]:
        """Insert (or refresh) the decision for a cache key. Never deletes.

        A human decision overwrites the classifier's for the same key — manual
        always wins — but the previous row's *content* is preserved in the
        caller's audit trail (the CLI prints it); the table keeps one row per
        key so lookups stay exact. ``attempts`` is monotonic (a manual
        overwrite never resets the classifier calls already spent on the
        name). Returns ``(record, created)``.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO programme_scope_decisions
                    (cache_key, normalised_name, raw_name, institution_type, country,
                     decision, tier, confidence, rationale, evidence, model, prompt_version,
                     cached, needs_review, flags, definition_version, decided_by, attempts, note)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (cache_key) DO UPDATE SET
                    normalised_name = EXCLUDED.normalised_name,
                    raw_name = EXCLUDED.raw_name,
                    institution_type = EXCLUDED.institution_type,
                    country = EXCLUDED.country,
                    decision = EXCLUDED.decision,
                    tier = EXCLUDED.tier,
                    confidence = EXCLUDED.confidence,
                    rationale = EXCLUDED.rationale,
                    evidence = EXCLUDED.evidence,
                    model = EXCLUDED.model,
                    prompt_version = EXCLUDED.prompt_version,
                    cached = EXCLUDED.cached,
                    needs_review = EXCLUDED.needs_review,
                    flags = EXCLUDED.flags,
                    definition_version = EXCLUDED.definition_version,
                    decided_by = EXCLUDED.decided_by,
                    attempts = GREATEST(programme_scope_decisions.attempts, EXCLUDED.attempts),
                    note = EXCLUDED.note
                RETURNING *, (xmax = 0) AS inserted
                """,
                (
                    decision.cache_key,
                    decision.normalised_name,
                    decision.raw_name,
                    decision.institution_type,
                    decision.country,
                    decision.decision,
                    decision.tier,
                    decision.confidence,
                    decision.rationale,
                    _json(decision.evidence),
                    decision.model,
                    decision.prompt_version,
                    decision.cached,
                    decision.needs_review,
                    _json(decision.flags),
                    decision.definition_version,
                    decision.decided_by,
                    decision.attempts,
                    decision.note,
                ),
            ).fetchone()
        assert row is not None
        created = bool(row.pop("inserted", False))
        return _scope_decision(row), created

    def scope_decisions_needing_review(self, limit: int = 100) -> list[ProgrammeScopeDecision]:
        """The `uncertain` decisions a human must settle (the review queue)."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM programme_scope_decisions
                WHERE needs_review
                ORDER BY id
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [_scope_decision(row) for row in rows]

    def scope_counts(self) -> dict[str, int]:
        """Scoping totals for summaries: in/out of scope, tiers, queue size.

        ``review_queue`` counts LIVE programme rows awaiting review
        (``programmes.needs_review``) — the rows a human must actually
        settle. It deliberately does NOT count ``programme_scope_decisions``
        rows flagged ``needs_review``: decision rows are a cache/audit of
        past scoping answers (including superseded definition versions), so
        counting them reported a stale queue depth that no row awaited.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT count(*) FILTER (WHERE in_scope) AS in_scope,
                       count(*) FILTER (WHERE NOT in_scope) AS out_of_scope,
                       count(*) FILTER (WHERE scope_tier = 'rule') AS tier_rule,
                       count(*) FILTER (WHERE scope_tier = 'semantic') AS tier_semantic,
                       count(*) FILTER (WHERE scope_tier = 'manual') AS tier_manual,
                       count(*) FILTER (WHERE needs_review) AS review_queue
                FROM programmes
                """
            ).fetchone()
        counts = {key: int(value or 0) for key, value in dict(row).items()}
        # Alias: every consumer reads the same live queue depth under the
        # scope-prefixed name too; ``review_queue`` stays for existing readers.
        counts["scope_review_queue"] = counts["review_queue"]
        return counts

    def merge_into(
        self,
        source_id: int,
        target_id: int,
        *,
        inheritable_predicates: Any = None,
    ) -> dict[str, int]:
        """Fold duplicate ``source`` row into ``target`` and delete it.

        Programmes rows are materialised views of claims, so the duplicate row
        itself is deleted: ``cost_items`` are re-pointed at the surviving row,
        and ``field_sources`` entries are inherited only for identity —
        programme-name and recognition predicates (the survivor's own value
        wins for a predicate both rows recorded). Attribute sources
        (duration, internship, seats, medium, affiliation, exam) are never
        inherited: the folded row's attribute claim was qualified for that
        draft, and copying its pointer onto the survivor would cite a claim
        that does not prove the survivor (the survivor keeps its own
        draft-sourced attributes or stays honestly thin). ``inheritable``
        defaults to the committed registry vocabulary
        (:func:`fmd.ingest.programmes.merge_inheritable_predicates` over the
        default mapping); callers holding the registry mapping pass its set
        explicitly. Claims are untouched (append-only evidence). The counts
        are returned for the audit trail; merging a row into itself or a row
        that is already gone is a no-op, and a missing target is refused
        rather than orphaning.
        """
        if int(source_id) == int(target_id):
            return {"cost_items_moved": 0, "field_sources_inherited": 0, "rows_deleted": 0}
        if inheritable_predicates is None:
            from fmd.ingest.programmes import (
                ProgrammeMapping,
                merge_inheritable_predicates,
            )

            allowed = merge_inheritable_predicates(ProgrammeMapping.from_params(None))
        else:
            allowed = frozenset(str(item) for item in inheritable_predicates)
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT id, field_sources FROM programmes WHERE id = ANY(%s)",
                ([int(source_id), int(target_id)],),
            ).fetchall()
            by_id = {int(row["id"]): dict(row["field_sources"] or {}) for row in rows}
            if int(source_id) not in by_id:
                return {"cost_items_moved": 0, "field_sources_inherited": 0, "rows_deleted": 0}
            if int(target_id) not in by_id:
                raise ValueError(f"merge_into: target programme {target_id} does not exist")
            source = by_id[int(source_id)]
            target = by_id[int(target_id)]
            inherited = {
                key: value for key, value in source.items() if key not in target and key in allowed
            }
            if inherited:
                conn.execute(
                    "UPDATE programmes SET field_sources = %s WHERE id = %s",
                    (_json({**target, **inherited}), target_id),
                )
            cost_moved = conn.execute(
                "UPDATE cost_items SET programme_id = %s WHERE programme_id = %s",
                (target_id, source_id),
            ).rowcount
            deleted = conn.execute("DELETE FROM programmes WHERE id = %s", (source_id,)).rowcount
        return {
            "cost_items_moved": int(cost_moved or 0),
            "field_sources_inherited": len(inherited),
            "rows_deleted": int(deleted or 0),
        }


def _fallback_normalised_name(name: str) -> str:
    """Stable grouping key for callers that predate migration 0006.

    The materialisation stage supplies the real ER-normalised key; this is only
    a deterministic fallback so a legacy ``create()`` cannot blow up on the
    ``normalised_name NOT NULL`` constraint.
    """
    return " ".join(str(name or "").casefold().split())


def _programme_where(filters: ProgrammeFilter) -> tuple[str, list[Any]]:
    conditions: list[str] = []
    params: list[Any] = []
    if filters.credential_level:
        conditions.append("p.credential_level = %s")
        params.append(filters.credential_level)
    if filters.recognition_status:
        conditions.append("p.recognition_status = %s")
        params.append(filters.recognition_status)
    if filters.institution_id is not None:
        conditions.append("p.institution_id = %s")
        params.append(filters.institution_id)
    if filters.state:
        conditions.append("e.state = %s")
        params.append(filters.state)
    if filters.query:
        conditions.append("p.name ILIKE %s")
        params.append(f"%{filters.query}%")
    if filters.in_scope is not None:
        conditions.append("p.in_scope = %s")
        params.append(filters.in_scope)
    if filters.needs_review is not None:
        conditions.append("p.needs_review = %s")
        params.append(filters.needs_review)
    if filters.after_id is not None:
        conditions.append("p.id > %s")
        params.append(int(filters.after_id))
    return (" WHERE " + " AND ".join(conditions) if conditions else ""), params


def _scope_decision(row: dict[str, Any]) -> ProgrammeScopeDecision:
    return ProgrammeScopeDecision.model_validate(row)


class ScoresRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    @staticmethod
    def _insert_score_row(conn: Any, score: ScoreCreate, *, on_conflict: bool) -> Any:
        conflict = " ON CONFLICT DO NOTHING" if on_conflict else ""
        return conn.execute(
            f"""
            INSERT INTO scores
                (entity_id, scorer_version, weights_version, claims_hash, computed_at,
                 sub_scores_json, composite, composite_lo, composite_hi, evidence_tier,
                 result_json)
            VALUES (%s, %s, %s, %s, COALESCE(%s, now()), %s, %s, %s, %s, %s, %s)
            {conflict}
            RETURNING *
            """,
            (
                score.entity_id,
                score.scorer_version,
                score.weights_version,
                score.claims_hash,
                score.computed_at,
                _json(score.sub_scores),
                score.composite,
                score.composite_lo,
                score.composite_hi,
                score.evidence_tier,
                _json(score.result),
            ),
        ).fetchone()

    def create(self, score: ScoreCreate) -> ScoreRecord:
        with self.db.connection() as conn:
            row = self._insert_score_row(conn, score, on_conflict=False)
        assert row is not None
        return _score(row)

    def create_with_insight_set(
        self,
        score: ScoreCreate,
        *,
        insight_ids: list[Any] | None = None,
        coverage: dict[str, Any] | None = None,
    ) -> ScoreRecord:
        """Insert a score and its insight set in ONE transaction (CR-59).

        Scores are append-only and versioned, and migration 0036 backs the
        identity ``(entity_id, claims_hash, scorer_version, weights_version,
        predicate_registry_version, profile_hash)`` — the last two read from
        ``result_json`` — with a unique index, plus a unique index on
        ``insight_sets(scores_id)``. A persist of an identity that already
        exists returns the existing row and — when the caller supplied an
        insight set the row lacks — supplies it in the same transaction:
        idempotency is enforced by the schema, not only by the caller's
        skip check, so ``--force`` and concurrent reruns cannot duplicate.
        Any failure (including the insight insert) rolls back the score row:
        a score never exists without its insight set when one was supplied.
        """
        result = score.result or {}
        predicate_version = result.get("predicate_registry_version")
        profile_hash = result.get("profile_hash")
        with self.db.connection() as conn:
            row = self._insert_score_row(conn, score, on_conflict=True)
            if row is None:
                existing = conn.execute(
                    """
                    SELECT * FROM scores
                    WHERE entity_id = %s AND claims_hash = %s
                      AND scorer_version = %s AND weights_version = %s
                      AND COALESCE(result_json->>'predicate_registry_version', '')
                          = COALESCE(%s, '')
                      AND COALESCE(result_json->>'profile_hash', '') = COALESCE(%s, '')
                    ORDER BY id DESC LIMIT 1
                    """,
                    (
                        score.entity_id,
                        score.claims_hash,
                        score.scorer_version,
                        score.weights_version,
                        predicate_version,
                        profile_hash,
                    ),
                ).fetchone()
                if existing is None:  # pragma: no cover - conflict without identity match
                    raise DatabaseError(
                        "score insert conflicted but no row matches its identity "
                        f"(entity={score.entity_id}, claims_hash={score.claims_hash})"
                    )
                record = _score(existing)
                if insight_ids is not None:
                    # Patch-review m2: the existing row may have been
                    # written without an insight set; a persist carrying
                    # insights supplies it (still one transaction, still
                    # one row per scores_id via the unique index).
                    conn.execute(
                        """
                        INSERT INTO insight_sets
                            (entity_id, scores_id, insight_ids_json, coverage_json)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (scores_id) DO NOTHING
                        """,
                        (
                            record.entity_id,
                            record.id,
                            _json(insight_ids),
                            _json(coverage),
                        ),
                    )
                return record
            record = _score(row)
            if insight_ids is not None:
                conn.execute(
                    """
                    INSERT INTO insight_sets
                        (entity_id, scores_id, insight_ids_json, coverage_json)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (scores_id) DO NOTHING
                    """,
                    (
                        record.entity_id,
                        record.id,
                        _json(insight_ids),
                        _json(coverage),
                    ),
                )
        return record

    def invalidated_score_ids(self, entity_id: int) -> set[int]:
        """Score ids a merge/unmerge recorded as invalidated for ``entity_id``.

        Invalidation lives in the append-only ``er_audit`` row rather than a new
        mutable column, so the merge decision and the scores it invalidated stay
        in one audit record.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT features_json FROM er_audit
                WHERE (subject_entity_id = %s OR candidate_entity_id = %s)
                  AND features_json ? 'scores_invalidated'
                """,
                (entity_id, entity_id),
            ).fetchall()
        invalidated: set[int] = set()
        for row in rows:
            block = (row["features_json"] or {}).get("scores_invalidated") or {}
            for key in ("source", "target"):
                invalidated.update(int(value) for value in block.get(key) or [])
        return invalidated

    def latest_for_entity(
        self, entity_id: int, *, include_stale: bool = False
    ) -> ScoreRecord | None:
        invalidated = self.invalidated_score_ids(entity_id)
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM scores WHERE entity_id = %s ORDER BY computed_at DESC, id DESC",
                (entity_id,),
            ).fetchall()
        for row in rows:
            record = _score(row)
            if record.id in invalidated:
                if not include_stale:
                    continue
                record = record.model_copy(update={"stale": True})
            return record
        return None

    def list_for_entity(self, entity_id: int, *, include_stale: bool = True) -> list[ScoreRecord]:
        invalidated = self.invalidated_score_ids(entity_id)
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM scores WHERE entity_id = %s ORDER BY computed_at DESC, id DESC",
                (entity_id,),
            ).fetchall()
        records: list[ScoreRecord] = []
        for row in rows:
            record = _score(row)
            stale = record.id in invalidated
            if stale:
                if not include_stale:
                    continue
                record = record.model_copy(update={"stale": True})
            records.append(record)
        return records


class ExamsRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def materialisation_claims(self, predicates: Sequence[str]) -> list[dict[str, Any]]:
        """Supported claims that may fill an exam window, with their extraction.

        Only positively verified, unsuperseded, non-modelled claims from
        ``role='evidence'`` documents: a navigation/inventory payload is an
        index, never a published window. ``predicates`` is the caller's window
        vocabulary (the exam family), so the repo stays generic.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.extraction_id, c.entity_id, c.predicate,
                       c.value_json AS value, c.unit, c.qualifier_json AS qualifier,
                       c.confidence, c.observed_at, c.method, c.superseded_by,
                       c.quote, c.verification_status, d.url AS document_url
                FROM claims c
                JOIN extractions x ON x.id = c.extraction_id
                JOIN snapshots s ON s.id = x.snapshot_id
                JOIN documents d ON d.id = s.document_id
                WHERE c.verification_status = 'supported'
                  AND c.superseded_by IS NULL AND c.retired_at IS NULL
                  AND c.method <> 'modelled'
                  AND d.role = 'evidence'
                  AND c.predicate = ANY(%s)
                ORDER BY c.id
                """,
                (list(predicates),),
            ).fetchall()
        return [dict(row) for row in rows]

    def upsert(self, exam: ExamSeed) -> ExamRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO exams
                    (id, name, country, scope, provider, registration_opens,
                     registration_closes, earliest_sitting, latest_sitting, requires_travel,
                     remote_options, fee_amount, currency, source_claim_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    country = EXCLUDED.country,
                    scope = EXCLUDED.scope,
                    provider = EXCLUDED.provider,
                    requires_travel = EXCLUDED.requires_travel,
                    remote_options = EXCLUDED.remote_options,
                    fee_amount = COALESCE(EXCLUDED.fee_amount, exams.fee_amount),
                    currency = COALESCE(EXCLUDED.currency, exams.currency)
                RETURNING *
                """,
                (
                    exam.id,
                    exam.name,
                    exam.country,
                    exam.scope,
                    exam.provider,
                    exam.registration_opens,
                    exam.registration_closes,
                    exam.earliest_sitting,
                    exam.latest_sitting,
                    exam.requires_travel,
                    exam.remote_options,
                    exam.fee_amount,
                    exam.currency,
                    exam.source_claim_id,
                ),
            ).fetchone()
        assert row is not None
        return ExamRecord.model_validate(row)

    def get(self, exam_id: str) -> ExamRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM exams WHERE id = %s", (exam_id,)).fetchone()
        return ExamRecord.model_validate(row) if row else None

    def list(self, country: str | None = None) -> list[ExamRecord]:
        if country is None:
            sql, params = "SELECT * FROM exams ORDER BY id", ()
        else:
            sql, params = "SELECT * FROM exams WHERE country = %s ORDER BY id", (country,)
        with self.db.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [ExamRecord.model_validate(row) for row in rows]

    def upsert_window(self, window: ExamWindowCreate) -> ExamWindowRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO exam_windows
                    (exam_id, cycle_year, registration_opens, registration_closes,
                     sitting_dates_json, source_claim_id, observed_at)
                VALUES (%s, %s, %s, %s, %s, %s, COALESCE(%s, now()))
                ON CONFLICT (exam_id, cycle_year) DO UPDATE SET
                    registration_opens = EXCLUDED.registration_opens,
                    registration_closes = EXCLUDED.registration_closes,
                    sitting_dates_json = EXCLUDED.sitting_dates_json,
                    source_claim_id = EXCLUDED.source_claim_id,
                    observed_at = EXCLUDED.observed_at
                RETURNING *
                """,
                (
                    window.exam_id,
                    window.cycle_year,
                    window.registration_opens,
                    window.registration_closes,
                    _json(window.sitting_dates),
                    window.source_claim_id,
                    window.observed_at,
                ),
            ).fetchone()
        assert row is not None
        return ExamWindowRecord.model_validate(row)

    def list_windows(self, exam_id: str) -> list[ExamWindowRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM exam_windows WHERE exam_id = %s ORDER BY cycle_year DESC",
                (exam_id,),
            ).fetchall()
        return [ExamWindowRecord.model_validate(row) for row in rows]


class CostItemsRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def create(self, item: CostItemCreate) -> CostItemRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO cost_items
                    (programme_id, entity_id, category, label, amount, currency, period, basis,
                     source_claim_id, confidence, method)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    item.programme_id,
                    item.entity_id,
                    item.category,
                    item.label,
                    item.amount,
                    item.currency,
                    item.period,
                    item.basis,
                    item.source_claim_id,
                    item.confidence,
                    item.method,
                ),
            ).fetchone()
        assert row is not None
        return CostItemRecord.model_validate(row)

    def list_for_programme(self, programme_id: int) -> list[CostItemRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM cost_items WHERE programme_id = %s ORDER BY id",
                (programme_id,),
            ).fetchall()
        return [CostItemRecord.model_validate(row) for row in rows]

    def list_for_entity(self, entity_id: int) -> list[CostItemRecord]:
        """Institution-level rows: fees the document scoped to the whole entity."""
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM cost_items WHERE entity_id = %s ORDER BY id",
                (entity_id,),
            ).fetchall()
        return [CostItemRecord.model_validate(row) for row in rows]

    def claims_for_materialisation(self, predicates: Sequence[str]) -> list[dict[str, Any]]:
        """Every stored claim of the fee vocabulary, with its document context.

        Deliberately unfiltered by verification status: a rejected, superseded
        or modelled fee claim is part of the accounting (it is reported by
        reason), never silently absent. The caller applies the eligibility
        rule, exactly as the pure planner documents.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.extraction_id, c.entity_id, c.predicate,
                       c.value_json AS value, c.unit, c.qualifier_json AS qualifier,
                       c.confidence, c.observed_at, c.method, c.superseded_by,
                       c.quote, c.verification_status, c.verification_notes,
                       d.role AS document_role
                FROM claims c
                JOIN extractions x ON x.id = c.extraction_id
                JOIN snapshots s ON s.id = x.snapshot_id
                JOIN documents d ON d.id = s.document_id
                WHERE c.predicate = ANY(%s)
                ORDER BY c.id
                """,
                (list(predicates),),
            ).fetchall()
        return [dict(row) for row in rows]

    def extraction_outcome_counts(
        self, predicates: Sequence[str], families: Sequence[str]
    ) -> list[dict[str, Any]]:
        """Non-resolved extraction outcomes of the fee vocabulary, by reason.

        A fee field that no window resolved is the pre-claim reason a cost row
        cannot exist (a bare number with no currency, a missing period, a quote
        that occurs twice). Counting it beside the claim reasons keeps
        ``cost_items 0`` explainable even when the rejection happened before a
        claim was written. A field resolved in ANY window of the same latest
        extraction is excluded: it did produce a claim, which the claim
        accounting already covers.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                WITH latest AS (
                    SELECT DISTINCT ON (snapshot_id) id, structure_json
                    FROM extractions
                    WHERE structure_json->>'family' = ANY(%s)
                    ORDER BY snapshot_id, id DESC
                ), outcomes AS (
                    SELECT latest.id AS extraction_id,
                           o->>'field' AS field,
                           o->>'predicate' AS predicate,
                           o->>'outcome' AS outcome,
                           o->>'detail' AS detail,
                           bool_or(o->>'outcome' = 'resolved')
                               OVER (PARTITION BY latest.id, o->>'field') AS resolved_any
                    FROM latest, jsonb_array_elements(latest.structure_json->'outcomes') o
                    WHERE o->>'predicate' = ANY(%s)
                )
                SELECT predicate, outcome, detail, count(*) AS count
                FROM outcomes
                WHERE NOT resolved_any
                GROUP BY predicate, outcome, detail
                ORDER BY predicate, outcome, count(*) DESC, detail
                """,
                (list(families), list(predicates)),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_for_source(self, source_claim_id: int) -> list[CostItemRecord]:
        """The rows one claim produced (the idempotency key is the claim)."""
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM cost_items WHERE source_claim_id = %s ORDER BY id",
                (source_claim_id,),
            ).fetchall()
        return [CostItemRecord.model_validate(row) for row in rows]

    def replace_for_source(self, source_claim_id: int, items: Sequence[CostItemCreate]) -> int:
        """Replace every row a claim produced, atomically. Returns rows written.

        One claim can target several programmes; a target that disappeared must
        not linger, so the old set is deleted in the same transaction as the new
        one is inserted.
        """
        with self.db.connection() as conn:
            conn.execute("DELETE FROM cost_items WHERE source_claim_id = %s", (source_claim_id,))
            for item in items:
                conn.execute(
                    """
                    INSERT INTO cost_items
                        (programme_id, entity_id, category, label, amount, currency, period, basis,
                         source_claim_id, confidence, method)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        item.programme_id,
                        item.entity_id,
                        item.category,
                        item.label,
                        item.amount,
                        item.currency,
                        item.period,
                        item.basis,
                        item.source_claim_id,
                        item.confidence,
                        item.method,
                    ),
                )
        return len(items)

    def delete_for_source(self, source_claim_id: int) -> int:
        """Delete the rows one claim produced. Returns the number removed."""
        with self.db.connection() as conn:
            rows = conn.execute(
                "DELETE FROM cost_items WHERE source_claim_id = %s RETURNING id",
                (source_claim_id,),
            ).fetchall()
        return len(rows)


class FinancingOptionsRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def create(self, option: FinancingOptionCreate) -> FinancingOptionRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO financing_options
                    (scope, lender, scheme, rate_min, rate_max, collateral_rules, max_amount,
                     moratorium_months, tenure_months, subsidy_rules, source_claim_id,
                     observed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s, now()))
                RETURNING *
                """,
                (
                    option.scope,
                    option.lender,
                    option.scheme,
                    option.rate_min,
                    option.rate_max,
                    option.collateral_rules,
                    option.max_amount,
                    option.moratorium_months,
                    option.tenure_months,
                    option.subsidy_rules,
                    option.source_claim_id,
                    option.observed_at,
                ),
            ).fetchone()
        assert row is not None
        return FinancingOptionRecord.model_validate(row)

    def list(self, scope: str | None = None) -> list[FinancingOptionRecord]:
        if scope is None:
            sql, params = "SELECT * FROM financing_options ORDER BY id", ()
        else:
            sql, params = (
                "SELECT * FROM financing_options WHERE scope = %s ORDER BY id",
                (scope,),
            )
        with self.db.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [FinancingOptionRecord.model_validate(row) for row in rows]


class LLMCallsRepo:
    """Audit sink implementing the router's ``LLMCallSink`` protocol."""

    def __init__(self, database: Database) -> None:
        self.db = database

    def record(self, call: LLMCallLog) -> int:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO llm_calls
                    (purpose, prompt_sha256, prompt_path, model, provider, params_json,
                     raw_response, tokens_in, tokens_out, latency_ms, cost_usd, cache_hit)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    call.purpose,
                    call.prompt_sha256,
                    call.prompt_path,
                    call.model,
                    call.provider,
                    _json(call.params),
                    call.raw_response,
                    call.tokens_in,
                    call.tokens_out,
                    call.latency_ms,
                    call.cost_usd,
                    call.cache_hit,
                ),
            ).fetchone()
        return int(row["id"]) if row else 0

    def list_for_purpose(self, purpose: str, limit: int = 100) -> list[LLMCallRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM llm_calls WHERE purpose = %s "
                "ORDER BY created_at DESC, id DESC LIMIT %s",
                (purpose, limit),
            ).fetchall()
        return [LLMCallRecord.model_validate(row) for row in rows]

    def spend_since(self, since: datetime) -> Decimal:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT COALESCE(sum(cost_usd), 0) AS total FROM llm_calls WHERE created_at >= %s",
                (since,),
            ).fetchone()
        return Decimal(row["total"]) if row else Decimal(0)


class PipelineRunsRepo:
    """The SQL run ledger: one row per stage execution (migration 0003)."""

    def __init__(self, database: Database) -> None:
        self.db = database

    def record(self, run: PipelineRunCreate) -> PipelineRunRecord:
        # Idempotent on run_id: re-recording the same run updates its terminal
        # state instead of duplicating a row (a worker may retry a ledger write).
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO pipeline_runs
                    (run_id, stage, started_at, finished_at, counts_json, errors_json, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id) DO UPDATE SET
                    stage = EXCLUDED.stage,
                    started_at = EXCLUDED.started_at,
                    finished_at = EXCLUDED.finished_at,
                    counts_json = EXCLUDED.counts_json,
                    errors_json = EXCLUDED.errors_json,
                    status = EXCLUDED.status
                RETURNING *
                """,
                (
                    run.run_id,
                    run.stage,
                    run.started_at,
                    run.finished_at,
                    _json(run.counts),
                    _json(run.errors),
                    run.status,
                ),
            ).fetchone()
        assert row is not None
        return _pipeline_run(row)

    def get(self, run_id: str) -> PipelineRunRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM pipeline_runs WHERE run_id = %s", (run_id,)
            ).fetchone()
        return _pipeline_run(row) if row else None

    def list(
        self,
        *,
        stage: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[PipelineRunRecord]:
        conditions: list[str] = []
        params: list[Any] = []
        if stage is not None:
            conditions.append("stage = %s")
            params.append(stage)
        if status is not None:
            conditions.append("status = %s")
            params.append(status)
        where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM pipeline_runs{where} "  # noqa: S608
                "ORDER BY started_at DESC, run_id LIMIT %s",
                tuple(params),
            ).fetchall()
        return [_pipeline_run(row) for row in rows]


class PipelineRunQualityRepo:
    """The logs-manager quality-stats store (migration 0014).

    One row per run_id, idempotent upsert: recomputing a run replaces the row
    instead of duplicating it. Readable without the run directory on disk.
    """

    def __init__(self, database: Database) -> None:
        self.db = database

    def record(
        self,
        *,
        run_id: str,
        stats: dict[str, Any],
        insights: list[dict[str, Any]] | None = None,
        incidents: list[dict[str, Any]] | None = None,
        schema_version: int = 1,
    ) -> PipelineRunQualityRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO pipeline_run_quality
                    (run_id, schema_version, stats_json, insights_json, incidents_json)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (run_id) DO UPDATE SET
                    schema_version = EXCLUDED.schema_version,
                    stats_json = EXCLUDED.stats_json,
                    insights_json = EXCLUDED.insights_json,
                    incidents_json = EXCLUDED.incidents_json,
                    computed_at = now()
                RETURNING *
                """,
                (
                    run_id,
                    schema_version,
                    _json(stats),
                    _json(insights or []),
                    _json(incidents or []),
                ),
            ).fetchone()
        assert row is not None
        return _pipeline_run_quality(row)

    def get(self, run_id: str) -> PipelineRunQualityRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM pipeline_run_quality WHERE run_id = %s", (run_id,)
            ).fetchone()
        return _pipeline_run_quality(row) if row else None

    def list(self, *, limit: int = 50) -> list[PipelineRunQualityRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM pipeline_run_quality ORDER BY computed_at DESC, run_id LIMIT %s",
                (limit,),
            ).fetchall()
        return [_pipeline_run_quality(row) for row in rows]


class DocumentParsesRepo:
    """The parse-cache lookup table (migration 0011, W10 batched acquire).

    Rows point at content-addressed payload objects in the snapshot store; the
    write order is always object first, row second, so an interrupted write
    leaves an unreachable orphan object (harmless, content-addressed) and never
    a row that reads back as a hit.
    """

    def __init__(self, database: Database) -> None:
        self.db = database

    def put(self, parse: DocumentParsePut) -> DocumentParseRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO document_parses
                    (key_digest, snapshot_sha256, tier, policy_digest, schema_version,
                     object_sha256, pages, parser, parser_version)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (key_digest) DO UPDATE SET
                    object_sha256 = EXCLUDED.object_sha256,
                    pages = EXCLUDED.pages,
                    parser = EXCLUDED.parser,
                    parser_version = EXCLUDED.parser_version
                RETURNING *
                """,
                (
                    parse.key_digest,
                    parse.snapshot_sha256,
                    parse.tier,
                    parse.policy_digest,
                    parse.schema_version,
                    parse.object_sha256,
                    parse.pages,
                    parse.parser,
                    parse.parser_version,
                ),
            ).fetchone()
        assert row is not None
        return _document_parse(row)

    def get(self, key_digest: str) -> DocumentParseRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM document_parses WHERE key_digest = %s", (key_digest,)
            ).fetchone()
        return _document_parse(row) if row else None

    def count(self) -> int:
        with self.db.connection() as conn:
            row = conn.execute("SELECT count(*) AS n FROM document_parses").fetchone()
        return int(row["n"]) if row else 0


GapfillRequestStatus = Literal["pending", "consumed", "failed", "superseded"]


class GapfillRequestCreate(RowModel):
    """One targeted re-extraction request emitted by the gap-fill stage.

    It carries a question and a hint, never a value: the extract stage answers
    it through the normal prompt/schema/validation path.
    """

    gap_id: str
    snapshot_id: int
    extraction_id: int
    document_id: int
    entity_id: int | None = None
    family: str
    field: str
    predicate: str | None = None
    question: str
    hint: str | None = None


class GapfillRequestRecord(GapfillRequestCreate):
    id: int
    status: GapfillRequestStatus = "pending"
    #: How many times this (snapshot, field) has been queued (migration 0022).
    attempts: int = 1
    consumed_by_extraction_id: int | None = None
    failure_reason: str | None = None
    created_at: datetime | None = None
    consumed_at: datetime | None = None
    #: Transient (never a column): True only when the ``create`` call that
    #: returned this record actually queued it (inserted or re-queued). A
    #: terminal/exhausted row comes back unchanged with False, so a caller can
    #: never report a pending request that does not exist.
    queued_now: bool = False


class GapfillRepo:
    """Read side of the gap-fill stage: latest extractions + their context."""

    def __init__(self, database: Database) -> None:
        self.db = database

    def list_latest_extractions(self, limit: int) -> list[dict[str, Any]]:
        """The newest extraction of the next ``limit`` snapshots, newest first.

        CR-67: the bound is a *keyset window over snapshots applied in SQL
        before* ``DISTINCT ON``, with the cursor persisted in
        ``gapfill_scan_cursor``. Previously ``DISTINCT ON`` scanned every
        extraction in the corpus and ``LIMIT`` truncated the result, so once
        the corpus exceeded ``max_extractions_scanned`` the oldest snapshots'
        gaps were never collected. Each cycle advances to the next window and
        wraps at the end of the table, so every snapshot is visited within
        ``ceil(snapshots / limit)`` cycles at bounded scan cost.
        """
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit!r}")
        with self.db.connection() as conn:
            cursor_row = conn.execute(
                "SELECT last_snapshot_id FROM gapfill_scan_cursor WHERE id = 1"
            ).fetchone()
            cursor = int(cursor_row["last_snapshot_id"]) if cursor_row else 0
            window_ids = [
                int(row["id"])
                for row in conn.execute(
                    "SELECT id FROM snapshots WHERE id > %s ORDER BY id LIMIT %s",
                    (cursor, limit),
                ).fetchall()
            ]
            next_cursor = max(window_ids) if len(window_ids) == limit else 0
            conn.execute(
                "UPDATE gapfill_scan_cursor SET last_snapshot_id = %s WHERE id = 1",
                (next_cursor,),
            )
            if not window_ids:
                return []
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT DISTINCT ON (e.snapshot_id)
                        e.id            AS extraction_id,
                        e.snapshot_id,
                        e.tool,
                        e.tool_version,
                        e.model,
                        e.prompt_version,
                        e.schema_name,
                        e.schema_version,
                        e.structure_json,
                        e.page_range,
                        s.document_id,
                        d.url,
                        d.domain,
                        d.kind,
                        d.entity_id,
                        ent.canonical_name AS entity_name
                    FROM extractions e
                    JOIN snapshots s ON s.id = e.snapshot_id
                    JOIN documents d ON d.id = s.document_id
                    LEFT JOIN entities ent ON ent.id = d.entity_id
                    WHERE e.snapshot_id = ANY(%s)
                    ORDER BY e.snapshot_id, e.id DESC
                ) latest
                ORDER BY extraction_id DESC
                """,
                (window_ids,),
            ).fetchall()
        return [dict(row) for row in rows]

    def extraction_context(self, extraction_id: int) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT id, tool, tool_version, model, prompt_version, schema_name,
                       schema_version, text, structure_json, page_range
                FROM extractions WHERE id = %s
                """,
                (extraction_id,),
            ).fetchone()
        return dict(row) if row else None

    def held_urls_for_entity(self, entity_id: int | None) -> list[str]:
        """URLs with stored bytes for an institution (a document we already hold)."""
        if entity_id is None:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT d.url
                FROM documents d
                JOIN snapshots s ON s.document_id = d.id
                WHERE d.entity_id = %s
                ORDER BY d.url
                """,
                (entity_id,),
            ).fetchall()
        return [row["url"] for row in rows]


class GapfillRequestsRepo:
    """The re-extraction queue consumed by the extract stage."""

    def __init__(self, database: Database) -> None:
        self.db = database

    def create(
        self, request: GapfillRequestCreate, *, max_attempts: int = 1
    ) -> GapfillRequestRecord:
        """Queue a request, bounded per (snapshot, field).

        One row per (snapshot, field) ever: repeated gap-fill runs over the
        same abstention never multiply work. A pending row is returned as-is.
        A consumed/failed row is re-queued *in place* while
        ``attempts < max_attempts`` (the registry's per-field bound), so a gap
        that survives its first focused re-extraction gets one more honest
        attempt instead of a silent no-op. When the attempts are spent, a
        still-``consumed`` row is settled terminally as ``failed`` with
        ``failure_reason = 'field_exhausted'``: it never stays consumed forever
        with no outcome. When the row is exhausted or still pending, it comes
        back with ``queued_now=False``: the caller reports that nothing was
        queued, never a phantom request.
        """
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts!r}")
        # One atomic version-keyed upsert under a row lock: a transient failure
        # can be re-queued while attempts < max_attempts, a pending row stays
        # untouched, and an exhausted/terminal row is never resurrected.
        retryable = (
            "gapfill_requests.attempts < %s AND NOT ("
            + " OR ".join(
                "COALESCE(gapfill_requests.failure_reason, '') LIKE %s"
                for _ in _TERMINAL_GAPFILL_FAILURE_PREFIXES
            )
            + ")"
        )
        patterns = tuple(f"{prefix}%" for prefix in _TERMINAL_GAPFILL_FAILURE_PREFIXES)
        values = (
            request.gap_id,
            request.extraction_id,
            request.document_id,
            request.entity_id,
            request.family,
            request.field,
            request.predicate,
            request.question,
            request.hint,
        )
        with self.db.connection() as conn:
            previous = conn.execute(
                "SELECT status, attempts, failure_reason FROM gapfill_requests "
                "WHERE snapshot_id = %s AND field = %s FOR UPDATE",
                (request.snapshot_id, request.field),
            ).fetchone()
            row = conn.execute(
                f"""
                INSERT INTO gapfill_requests
                    (gap_id, snapshot_id, extraction_id, document_id, entity_id,
                     family, field, predicate, question, hint, attempts, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 1, 'pending')
                ON CONFLICT (snapshot_id, field) DO UPDATE SET
                    gap_id = CASE WHEN gapfill_requests.status = 'pending'
                                  THEN gapfill_requests.gap_id ELSE EXCLUDED.gap_id END,
                    extraction_id = CASE WHEN gapfill_requests.status = 'pending'
                                  THEN gapfill_requests.extraction_id
                                  ELSE EXCLUDED.extraction_id END,
                    document_id = CASE WHEN gapfill_requests.status = 'pending'
                                  THEN gapfill_requests.document_id
                                  ELSE EXCLUDED.document_id END,
                    entity_id = CASE WHEN gapfill_requests.status = 'pending'
                                  THEN gapfill_requests.entity_id ELSE EXCLUDED.entity_id END,
                    family = CASE WHEN gapfill_requests.status = 'pending'
                                  THEN gapfill_requests.family ELSE EXCLUDED.family END,
                    predicate = CASE WHEN gapfill_requests.status = 'pending'
                                  THEN gapfill_requests.predicate ELSE EXCLUDED.predicate END,
                    question = CASE WHEN gapfill_requests.status = 'pending'
                                  THEN gapfill_requests.question ELSE EXCLUDED.question END,
                    hint = CASE WHEN gapfill_requests.status = 'pending'
                                  THEN gapfill_requests.hint ELSE EXCLUDED.hint END,
                    status = CASE WHEN gapfill_requests.status = 'pending' THEN 'pending'
                                  WHEN {retryable} THEN 'pending'
                                  ELSE gapfill_requests.status END,
                    attempts = CASE WHEN gapfill_requests.status = 'pending'
                                    THEN gapfill_requests.attempts
                                    WHEN {retryable}
                                    THEN gapfill_requests.attempts + 1
                                    ELSE gapfill_requests.attempts END,
                    consumed_by_extraction_id = CASE
                        WHEN gapfill_requests.status = 'pending'
                            THEN gapfill_requests.consumed_by_extraction_id
                        WHEN {retryable} THEN NULL
                        ELSE gapfill_requests.consumed_by_extraction_id END,
                    consumed_at = CASE
                        WHEN gapfill_requests.status = 'pending' THEN gapfill_requests.consumed_at
                        WHEN {retryable} THEN NULL
                        ELSE gapfill_requests.consumed_at END,
                    failure_reason = CASE
                        WHEN gapfill_requests.status = 'pending'
                            THEN gapfill_requests.failure_reason
                        WHEN {retryable} THEN NULL
                        ELSE gapfill_requests.failure_reason END
                RETURNING *
                """,
                (
                    request.gap_id,
                    request.snapshot_id,
                    *values[1:],
                    *(value for _ in range(5) for value in (max_attempts, *patterns)),
                ),
            ).fetchone()
            terminal_prior = previous is not None and str(
                previous["failure_reason"] or ""
            ).startswith(_TERMINAL_GAPFILL_FAILURE_PREFIXES)
            queued_now = previous is None or (
                previous["status"] in ("consumed", "failed")
                and int(previous["attempts"]) < max_attempts
                and not terminal_prior
            )
            if (
                row is not None
                and row["status"] == "consumed"
                and int(row["attempts"]) >= max_attempts
            ):
                # Every bounded attempt was spent and the field is still a gap:
                # settle the row terminally instead of leaving it `consumed`
                # forever with no recorded outcome.
                settled = conn.execute(
                    """
                    UPDATE gapfill_requests
                    SET status = 'failed', failure_reason = 'field_exhausted'
                    WHERE id = %s AND status = 'consumed'
                    RETURNING *
                    """,
                    (row["id"],),
                ).fetchone()
                row = settled or row
        assert row is not None
        record = GapfillRequestRecord.model_validate(row)
        return record.model_copy(update={"queued_now": queued_now})

    def list_pending(self, limit: int | None = None) -> list[GapfillRequestRecord]:
        """Pending requests, oldest first.

        ``limit=None`` returns the whole queue: the extract drain must not be
        capped by ``--limit``, which bounds documents, not re-extractions.
        """
        query = """
            SELECT * FROM gapfill_requests
            WHERE status = 'pending'
            ORDER BY id
        """
        params: tuple[Any, ...] = ()
        if limit is not None:
            query += " LIMIT %s"
            params = (limit,)
        with self.db.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [GapfillRequestRecord.model_validate(row) for row in rows]

    def has_pending(self) -> bool:
        """True when a re-extraction request can be drained now.

        A request targets a snapshot that was already extracted, so it never
        appears in the extractable queue; the ``--until-drained`` probe reads
        this method to keep the chain alive until the drain has consumed it.
        ``pending`` is the only claimable state (``consumed``/``failed`` are
        settled), mirroring :meth:`list_pending`.

        A pending row whose target snapshot is parked in extract retry/backoff
        or whose document is parked in acquire retry/backoff is not work this
        cycle: the drain could only refuse it (``SnapshotsRepo.list_extractable``
        applies the same two gates), so the probe must not keep the loop alive
        while a cooldown runs out. The predicate is exactly the extract queue's
        own gate.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM gapfill_requests g
                WHERE g.status = 'pending'
                  AND NOT EXISTS (
                      SELECT 1 FROM retry_state r
                      WHERE r.subject_kind = 'snapshot' AND r.subject_id = g.snapshot_id
                        AND r.stage = 'extract'
                        AND (r.next_retry_at > now() OR r.attempts >= r.max_attempts)
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM retry_state r
                      WHERE r.subject_kind = 'document' AND r.subject_id = g.document_id
                        AND r.stage = 'acquire'
                        AND (r.next_retry_at > now() OR r.attempts >= r.max_attempts)
                  )
                LIMIT 1
                """
            ).fetchone()
        return row is not None

    def census(self) -> dict[str, int]:
        """Request rows by state, as ``"<status>"`` or ``"<status>:<reason>"``.

        The gap-fill summary records it at the end of every cycle so a run's
        queue state is readable without querying Postgres: how many requests
        are still pending, and why the terminal ones are terminal
        (``failed:field_exhausted``, ``failed:missing_parse_cache``, ...).
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT status, failure_reason, count(*) AS count
                FROM gapfill_requests
                GROUP BY status, failure_reason
                ORDER BY status, failure_reason
                """
            ).fetchall()
        census: dict[str, int] = {}
        for row in rows:
            key = str(row["status"])
            if row["failure_reason"]:
                key = f"{key}:{row['failure_reason']}"
            census[key] = int(row["count"])
        return census

    def pending_pairs(self) -> set[tuple[int, str]]:
        """``(snapshot_id, field)`` pairs whose request is still pending.

        A pending request is already queued for the extract drain: re-planning
        the same gap can only return the same row (``queued_now=False``) while
        spending a whole agent loop (search, fetch, planner calls). The gap
        context excludes these pairs exactly like terminal ones, so a queued
        gap is never collected twice.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT snapshot_id, field FROM gapfill_requests WHERE status = 'pending'"
            ).fetchall()
        return {(int(row["snapshot_id"]), str(row["field"])) for row in rows}

    def failed_pairs(self, *, max_attempts: int) -> set[tuple[int, str]]:
        """``(snapshot_id, field)`` pairs whose request is *terminal*.

        A transient ``failed`` row below the attempt bound is retryable through
        :meth:`create`, so it must stay visible to gap-fill collection; only a
        row at its attempt bound or carrying a terminal exhaustion reason
        (``field_exhausted``, ``extract_retry_exhausted:*``,
        ``acquisition_failed:*``) is excluded. A ``consumed`` row at the bound
        is terminal too - :meth:`consume` settles it ``failed``, and this clause
        covers the race where gap-fill reads the row before that settle lands.
        """
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts!r}")
        terminal_reasons = " OR ".join(
            "failure_reason LIKE %s" for _ in _TERMINAL_GAPFILL_FAILURE_PREFIXES
        )
        patterns = tuple(f"{prefix}%" for prefix in _TERMINAL_GAPFILL_FAILURE_PREFIXES)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT snapshot_id, field FROM gapfill_requests
                WHERE (status = 'failed'
                       AND (attempts >= %s OR {terminal_reasons}))
                   OR (status = 'consumed' AND attempts >= %s)
                """,
                (max_attempts, *patterns, max_attempts),
            ).fetchall()
        return {(int(row["snapshot_id"]), str(row["field"])) for row in rows}

    def get(self, request_id: int) -> GapfillRequestRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM gapfill_requests WHERE id = %s", (request_id,)
            ).fetchone()
        return GapfillRequestRecord.model_validate(row) if row else None

    def consume(
        self,
        request_id: int,
        extraction_id: int,
        *,
        produced_value: bool,
        max_attempts: int,
    ) -> GapfillRequestRecord:
        """Settle one pending request against the extraction that ran it.

        A request whose focused re-extraction produced no value for the field is
        terminal once its bounded attempts are spent: it is settled ``failed``
        with ``failure_reason = 'field_exhausted'`` instead of staying
        ``consumed`` forever (which let gap-fill re-plan it every cycle while it
        could never queue work again). Below the bound it stays ``consumed`` so
        :meth:`create` can queue the remaining attempt; a produced value always
        settles it ``consumed``.
        """
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts!r}")
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE gapfill_requests
                SET status = CASE WHEN %s OR attempts < %s
                                  THEN 'consumed' ELSE 'failed' END,
                    failure_reason = CASE WHEN %s OR attempts < %s
                                          THEN NULL ELSE 'field_exhausted' END,
                    consumed_by_extraction_id = %s,
                    consumed_at = now()
                WHERE id = %s AND status = 'pending'
                RETURNING *
                """,
                (
                    produced_value,
                    max_attempts,
                    produced_value,
                    max_attempts,
                    extraction_id,
                    request_id,
                ),
            ).fetchone()
        if row is None:
            raise DatabaseError(
                f"gapfill request {request_id} is not pending; it cannot be consumed twice"
            )
        return GapfillRequestRecord.model_validate(row)

    def fail(self, request_id: int, reason: str) -> GapfillRequestRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE gapfill_requests
                SET status = 'failed', failure_reason = %s
                WHERE id = %s AND status = 'pending'
                RETURNING *
                """,
                (reason, request_id),
            ).fetchone()
        if row is None:
            raise DatabaseError(f"gapfill request {request_id} is not pending; cannot fail it")
        return GapfillRequestRecord.model_validate(row)


class GapfillCooldownRecord(RowModel):
    """One bounded planning cooldown for a ``(snapshot, field)`` gap.

    ``attempts`` counts recorded stalls, ``next_retry_at`` is the exponential
    backoff gate the gap collector honours and ``max_attempts`` is the bound:
    at or above it the pair stays parked (the planner stalled every time it was
    tried, so another identical call is not worth its cost).
    """

    snapshot_id: int
    field: str
    attempts: int
    max_attempts: int
    next_retry_at: datetime
    last_reason: str | None = None
    updated_at: datetime | None = None


class GapfillCooldownsRepo:
    """Cooldown ledger for gaps whose planning stalled with no durable output.

    Keyed exactly like the request queue: one row per ``(snapshot, field)``.
    A stall (``planner_stalled``: the planner kept repeating a decision the
    state already forbade) produced nothing, so re-planning the same gap next
    cycle spends the whole gap budget on the same dead end - the drained run
    did it for 15 gaps on every cycle. The row parks the pair while its
    backoff has not elapsed and keeps it parked once the attempts are spent;
    a due row below the bound is collected again, and the next stall resumes
    the same backoff.
    """

    def __init__(self, database: Database) -> None:
        self.db = database

    def record_stall(
        self,
        snapshot_id: int,
        field: str,
        *,
        reason: str | None,
        max_attempts: int,
        backoff_s: int,
        max_backoff_s: int,
    ) -> GapfillCooldownRecord:
        """Record one stalled plan; schedule the next attempt with backoff."""
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts!r}")
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO gapfill_gap_cooldowns
                    (snapshot_id, field, attempts, max_attempts, next_retry_at, last_reason)
                VALUES (%s, %s, 1, %s, now() + make_interval(secs => %s), %s)
                ON CONFLICT (snapshot_id, field) DO UPDATE SET
                    attempts = gapfill_gap_cooldowns.attempts + 1,
                    max_attempts = EXCLUDED.max_attempts,
                    next_retry_at = now() + make_interval(secs => LEAST(
                        %s * power(2, gapfill_gap_cooldowns.attempts), %s)),
                    last_reason = EXCLUDED.last_reason,
                    updated_at = now()
                RETURNING *
                """,
                (snapshot_id, field, max_attempts, backoff_s, reason, backoff_s, max_backoff_s),
            ).fetchone()
        assert row is not None
        return GapfillCooldownRecord.model_validate(row)

    def cooled_pairs(self) -> set[tuple[int, str]]:
        """Pairs the gap collector must not collect now (backing off or spent)."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT snapshot_id, field FROM gapfill_gap_cooldowns
                WHERE next_retry_at > now() OR attempts >= max_attempts
                """
            ).fetchall()
        return {(int(row["snapshot_id"]), str(row["field"])) for row in rows}

    def due_pairs(self) -> set[tuple[int, str]]:
        """Cooled pairs collectable now: backoff elapsed, attempts unspent.

        The exact complement of :meth:`cooled_pairs`: a due pair is requeued
        by gap collection deterministically (first, flagged) instead of only
        when a later run happens to re-plan it, and an exhausted pair
        (``attempts >= max_attempts``) is never due whatever its stamp says.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT snapshot_id, field FROM gapfill_gap_cooldowns
                WHERE next_retry_at <= now() AND attempts < max_attempts
                """
            ).fetchall()
        return {(int(row["snapshot_id"]), str(row["field"])) for row in rows}

    def census(self) -> dict[str, int]:
        """Cooldown rows by state, as short codes: ``due``/``cooling``/``exhausted``.

        ``due`` is collectable now, ``cooling`` is still backing off below the
        bound, and ``exhausted`` is terminally parked. Recorded in the gap-fill
        summary so a due requeue is visible without querying Postgres.
        """
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT CASE WHEN attempts >= max_attempts THEN 'exhausted'
                            WHEN next_retry_at <= now() THEN 'due'
                            ELSE 'cooling' END AS state,
                       count(*) AS count
                FROM gapfill_gap_cooldowns
                GROUP BY 1
                ORDER BY 1
                """
            ).fetchall()
        return {str(row["state"]): int(row["count"]) for row in rows}

    def get(self, snapshot_id: int, field: str) -> GapfillCooldownRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM gapfill_gap_cooldowns WHERE snapshot_id = %s AND field = %s",
                (snapshot_id, field),
            ).fetchone()
        return GapfillCooldownRecord.model_validate(row) if row else None


class CrawlFrontierRepo:
    def __init__(self, database: Database) -> None:
        self.db = database

    def enqueue(self, item: FrontierUpsert) -> FrontierRecord:
        # Insert/dedupe only. ``LEAST`` keeps the earliest schedule for a URL
        # discovered twice; a retry must use ``set_next_allowed_at`` instead so
        # backoff can move the URL later. ``completed_at`` is deliberately not
        # written on conflict: a rediscovery must not reset the cadence clock.
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO crawl_frontier
                    (url, domain, priority, next_allowed_at, state, http_method, http_body,
                     request_headers, source_id, extraction_family, entity_id, document_role)
                VALUES (%s, %s, %s, COALESCE(%s, now()), %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (url) DO UPDATE SET
                    domain = EXCLUDED.domain,
                    priority = EXCLUDED.priority,
                    -- A terminal row keeps its later re-check stamp; live rows
                    -- keep the earliest discovery schedule as before.
                    next_allowed_at = CASE WHEN crawl_frontier.state IN ('done', 'failed')
                        THEN GREATEST(crawl_frontier.next_allowed_at,
                                      EXCLUDED.next_allowed_at)
                        ELSE LEAST(crawl_frontier.next_allowed_at,
                                   EXCLUDED.next_allowed_at) END,
                    state = CASE WHEN crawl_frontier.state IN ('done', 'failed')
                                 THEN crawl_frontier.state ELSE EXCLUDED.state END,
                    http_method = CASE
                        WHEN EXCLUDED.http_method = 'GET' AND crawl_frontier.http_method = 'POST'
                             AND EXCLUDED.http_body IS NULL
                        THEN crawl_frontier.http_method ELSE EXCLUDED.http_method END,
                    http_body = COALESCE(EXCLUDED.http_body, crawl_frontier.http_body),
                    request_headers = COALESCE(EXCLUDED.request_headers,
                                               crawl_frontier.request_headers),
                    source_id = COALESCE(EXCLUDED.source_id, crawl_frontier.source_id),
                    extraction_family = COALESCE(EXCLUDED.extraction_family,
                                                 crawl_frontier.extraction_family),
                    entity_id = COALESCE(EXCLUDED.entity_id, crawl_frontier.entity_id),
                    document_role = COALESCE(EXCLUDED.document_role,
                                             crawl_frontier.document_role),
                    updated_at = now()
                RETURNING *
                """,
                (
                    item.url,
                    item.domain,
                    item.priority,
                    item.next_allowed_at,
                    item.state,
                    item.http_method,
                    _json(item.http_body),
                    _json(item.request_headers),
                    item.source_id,
                    item.extraction_family,
                    item.entity_id,
                    item.document_role,
                ),
            ).fetchone()
        assert row is not None
        return FrontierRecord.model_validate(row)

    def set_next_allowed_at(self, url: str, when: datetime) -> FrontierRecord | None:
        """Unconditional schedule; the only way to push a retry later."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE crawl_frontier SET next_allowed_at = %s, updated_at = now()
                WHERE url = %s
                RETURNING *
                """,
                (when, url),
            ).fetchone()
        return FrontierRecord.model_validate(row) if row else None

    def count_queued_by_domain(self) -> dict[str, int]:
        """Queued frontier depth per registrable domain (admission census)."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT domain, count(*) AS n
                FROM crawl_frontier
                WHERE state = 'queued'
                GROUP BY domain
                """
            ).fetchall()
        return {str(row["domain"] or ""): int(row["n"]) for row in rows}

    def park_domain_queued(self, domain: str, until: datetime) -> int:
        """Stamp a domain's earlier-due queued rows with a timestamped cooldown.

        Rows stay ``queued`` (revivable when ``next_allowed_at`` passes), never
        deleted or excluded to save compute. Only rows due before ``until`` are
        moved, so a later cooldown/backoff already on a row is never shortened.
        """
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                UPDATE crawl_frontier
                SET next_allowed_at = %s, updated_at = now()
                WHERE domain = %s AND state = 'queued' AND next_allowed_at < %s
                """,
                (until, domain, until),
            )
            return int(cur.rowcount or 0)

    def bump_attempts(self, url: str, by: int = 1) -> FrontierRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE crawl_frontier SET attempts = attempts + %s, updated_at = now()
                WHERE url = %s
                RETURNING *
                """,
                (by, url),
            ).fetchone()
        return FrontierRecord.model_validate(row) if row else None

    def get(self, url: str) -> FrontierRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM crawl_frontier WHERE url = %s", (url,)).fetchone()
        return FrontierRecord.model_validate(row) if row else None

    def list_due(
        self,
        at: datetime,
        limit: int = 50,
        *,
        source_ids: Iterable[str] | None = None,
        min_share: int = 1,
        exclude_domains: Iterable[str] | None = None,
        exclude_source_ids: Iterable[str] | None = None,
        domain: str | None = None,
    ) -> list[FrontierRecord]:
        """Due rows in per-source rotation, then priority within a source.

        Discovery is durable, so the frontier is where source fairness lives:
        each row is ranked inside its source by priority, due time and URL, and
        the batch is ordered by round-robin turn (``min_share`` rows per source
        per round) before priority. Every source with due work therefore gets a
        claim before any source gets its second one; a source that runs out
        releases its turns to the others (max-min fair online). The reserved
        ``source_ids`` query keeps the same rotation inside that subset.

        ``exclude_domains``/``exclude_source_ids`` are the drain's cursor:
        rows it already has in flight (one fetch per domain), domains it
        quarantined or yield-stopped, and sources it stopped are filtered in
        the database. A page therefore holds only dispatchable rows and the
        caller never needs to buffer the backlog to skip them. ``domain``
        narrows the listing to one registrable domain (depth-first exhaustion).
        """
        wanted = [str(value) for value in (source_ids or ()) if value]
        excluded_domains = [str(value) for value in (exclude_domains or ()) if value]
        excluded_sources = [str(value) for value in (exclude_source_ids or ()) if value]
        share = max(1, int(min_share))
        window = """
            WITH due AS (
                SELECT cf.*,
                       row_number() OVER (
                           PARTITION BY COALESCE(cf.source_id, '')
                           ORDER BY cf.priority DESC, cf.next_allowed_at ASC, cf.url ASC
                       ) AS source_rank
                FROM crawl_frontier cf
                WHERE cf.state = 'queued' AND cf.next_allowed_at <= %s
            """
        filters = ""
        args: list[Any] = [at]
        if domain is not None:
            filters += " AND COALESCE(cf.domain, '') = %s"
            args.append(str(domain))
        if wanted:
            filters += " AND cf.source_id = ANY(%s)"
            args.append(wanted)
        if excluded_domains:
            filters += " AND COALESCE(cf.domain, '') <> ALL(%s)"
            args.append(excluded_domains)
        if excluded_sources:
            filters += " AND COALESCE(cf.source_id, '') <> ALL(%s)"
            args.append(excluded_sources)
        order = """
            )
            SELECT * FROM due
            ORDER BY (source_rank - 1) / %s, priority DESC, next_allowed_at ASC, url ASC
            LIMIT %s
        """
        args.extend([share, limit])
        with self.db.connection() as conn:
            rows = conn.execute(window + filters + order, tuple(args)).fetchall()
        return [FrontierRecord.model_validate(row) for row in rows]

    def count_due_by_source(self, at: datetime) -> dict[str, int]:
        """Due queued rows per source: what a drain left deferred."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT COALESCE(source_id, '') AS source_id, count(*) AS n
                FROM crawl_frontier
                WHERE state = 'queued' AND next_allowed_at <= %s
                GROUP BY 1
                """,
                (at,),
            ).fetchall()
        return {str(row["source_id"]): int(row["n"]) for row in rows}

    def due_domain_census(
        self,
        at: datetime,
        *,
        exclude_domains: Iterable[str] | None = None,
        exclude_source_ids: Iterable[str] | None = None,
    ) -> list[DomainCensus]:
        """Due frontier work grouped by registrable domain (exhaustion input).

        One row per domain with due queued refs, carrying the evidence signals
        used to order domain selection. Mirrored exactly by
        ``InMemoryFrontierRepo.due_domain_census``.
        """
        sql = """
            SELECT COALESCE(domain, '') AS domain,
                   count(*) AS due,
                   max(priority) AS max_priority,
                   sum(priority) AS sum_priority,
                   array_agg(DISTINCT COALESCE(source_id, '') ORDER BY COALESCE(source_id, ''))
                       AS source_ids
            FROM crawl_frontier
            WHERE state = 'queued' AND next_allowed_at <= %s
        """
        args: list[Any] = [at]
        excluded_domains = [str(value) for value in (exclude_domains or ()) if value]
        excluded_sources = [str(value) for value in (exclude_source_ids or ()) if value]
        if excluded_domains:
            sql += " AND COALESCE(domain, '') <> ALL(%s)"
            args.append(excluded_domains)
        if excluded_sources:
            sql += " AND COALESCE(source_id, '') <> ALL(%s)"
            args.append(excluded_sources)
        sql += " GROUP BY 1 ORDER BY 1"
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(args)).fetchall()
        return [
            DomainCensus(
                domain=str(row["domain"]),
                due=int(row["due"]),
                max_priority=int(row["max_priority"] or 0),
                sum_priority=int(row["sum_priority"] or 0),
                source_ids=tuple(str(value) for value in row["source_ids"] or ()),
            )
            for row in rows
        ]

    def has_pending(
        self, at: datetime, *, source_cadence_days: Mapping[str, float] | None = None
    ) -> bool:
        """Is there frontier work a drain cycle could do now?

        A ``queued`` row counts only once ``next_allowed_at`` has elapsed: a
        row waiting out retry/rate-limit backoff is not work this cycle can do,
        and counting it would busy-loop the ``--until-drained`` chain. The same
        stamp decides the parked rows: ``failed`` and ``quarantined`` rows and
        404/410 expired ``done`` rows count again when ``revive_due`` can wake
        them. ``in_progress`` is a durable claim. It counts as pending because a
        later cycle requeues it once its lease expires (crash recovery,
        :meth:`requeue_in_progress`): a claim left by a killed crawl is exactly
        the work the drain loop must still run, not a row to forget.
        """
        sql = """
                SELECT EXISTS (
                    SELECT 1 FROM crawl_frontier
                    WHERE (state = 'queued' AND next_allowed_at <= %s)
                       OR state = 'in_progress'
                       OR (state IN ('failed', 'quarantined') AND next_allowed_at <= %s)
                       OR (state = 'done' AND expired_at IS NOT NULL
                           AND next_allowed_at <= %s)
        """
        args: list[Any] = [at, at, at]
        if source_cadence_days:
            pairs = [(str(k), float(v)) for k, v in source_cadence_days.items()]
            if pairs:
                values = ", ".join("(%s, %s)" for _ in pairs)
                sql += f""" OR (state = 'done' AND expired_at IS NULL AND EXISTS (
                        SELECT 1 FROM (VALUES {values}) AS c(source_id, cadence_days)
                        WHERE c.source_id = COALESCE(crawl_frontier.source_id, '')
                          AND COALESCE(crawl_frontier.completed_at,
                                       crawl_frontier.next_allowed_at)
                              <= %s - (c.cadence_days * interval '1 day')
                    ))
                """
                args.extend(value for pair in pairs for value in pair)
                args.append(at)
        sql += "                ) AS pending"
        with self.db.connection() as conn:
            row = conn.execute(sql, tuple(args)).fetchone()
        return bool(row and row["pending"])

    def set_state(
        self,
        url: str,
        state: Literal["queued", "in_progress", "done", "failed", "quarantined"],
        tier_used: str | None = None,
        attempts: int | None = None,
    ) -> FrontierRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE crawl_frontier SET
                    state = %s,
                    tier_used = COALESCE(%s, tier_used),
                    attempts = COALESCE(%s, attempts),
                    updated_at = now()
                WHERE url = %s
                RETURNING *
                """,
                (state, tier_used, attempts, url),
            ).fetchone()
        return FrontierRecord.model_validate(row) if row else None

    def stamp_completed_at(self, url: str, when: datetime) -> None:
        """Stamp the completion time cadence revival measures age from.

        Mirror of :meth:`fmd.frontier.queue.InMemoryFrontierRepo.stamp_completed_at`
        called by :meth:`fmd.frontier.queue.Frontier.complete`. A rediscovery
        upsert leaves this stamp alone; a cadence revival clears it.
        """
        with self.db.connection() as conn:
            conn.execute(
                "UPDATE crawl_frontier SET completed_at = %s WHERE url = %s",
                (when, url),
            )

    def requeue_in_progress(self, at: datetime | None = None, lease_s: float | None = None) -> int:
        """Release *stale* claims only (lease semantics, ARCH-18).

        A claim is committed before its fetch, so a crash leaves it behind, but
        a live concurrent drain may hold a fresh claim. Only claims untouched
        for at least the registry lease (``get_fetch_policy().frontier_lease_s``)
        are resumable work; ``at``/``lease_s`` are test/time-travel overrides.
        """
        when = at or datetime.now(UTC)
        lease = get_fetch_policy().frontier_lease_s if lease_s is None else float(lease_s)
        cutoff = when - timedelta(seconds=lease)
        with self.db.connection() as conn:
            cursor = conn.execute(
                """
                UPDATE crawl_frontier SET state = 'queued', updated_at = now()
                WHERE state = 'in_progress'
                  AND (updated_at IS NULL OR updated_at <= %s)
                """,
                (cutoff,),
            )
            return int(cursor.rowcount or 0)

    def expire(self, url: str, when: datetime, tier: str | None = None) -> FrontierRecord | None:
        """Park a 404/410 row: ``done`` + a re-check stamp + the expired marker.

        ``expired_at`` is what lets :meth:`revive_expired` wake exactly these
        rows later: a normal ``done`` row also has a ``next_allowed_at`` in the
        past, so the stamp alone cannot distinguish them (migration 0018).
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                UPDATE crawl_frontier SET
                    state = 'done',
                    next_allowed_at = %s,
                    expired_at = %s,
                    tier_used = COALESCE(%s, tier_used),
                    attempts = attempts + 1,
                    updated_at = now()
                WHERE url = %s
                RETURNING *
                """,
                (when, when, tier, url),
            ).fetchone()
        return FrontierRecord.model_validate(row) if row else None

    def revive_failed(self, at: datetime, limit: int | None = None) -> int:
        """Requeue failed rows whose stamped recheck time has elapsed.

        ``limit`` caps how many rows wake up (oldest recheck first): retries are
        real work, but an unbounded revival would starve new discoveries.
        """
        with self.db.connection() as conn:
            if limit is None:
                cursor = conn.execute(
                    """
                    UPDATE crawl_frontier SET state = 'queued', updated_at = now()
                    WHERE state = 'failed' AND next_allowed_at <= %s
                    """,
                    (at,),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE crawl_frontier SET state = 'queued', updated_at = now()
                    WHERE url IN (
                        SELECT url FROM crawl_frontier
                        WHERE state = 'failed' AND next_allowed_at <= %s
                        ORDER BY next_allowed_at ASC, url ASC
                        LIMIT %s
                    )
                    """,
                    (at, limit),
                )
            return int(cursor.rowcount or 0)

    def revive_expired(self, at: datetime, limit: int | None = None) -> int:
        """Requeue 404/410-expired rows whose re-check stamp has elapsed.

        The expired row is ``done`` + ``expired_at`` + a future
        ``next_allowed_at``; once the stamp passes, the URL is due again and
        the marker is cleared so a successful retry is an ordinary ``done``
        row. ``limit`` caps how many wake up (oldest re-check first), exactly
        like :meth:`revive_failed`.
        """
        with self.db.connection() as conn:
            if limit is None:
                cursor = conn.execute(
                    """
                    UPDATE crawl_frontier
                    SET state = 'queued', expired_at = NULL, updated_at = now()
                    WHERE state = 'done' AND expired_at IS NOT NULL
                      AND next_allowed_at <= %s
                    """,
                    (at,),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE crawl_frontier
                    SET state = 'queued', expired_at = NULL, updated_at = now()
                    WHERE url IN (
                        SELECT url FROM crawl_frontier
                        WHERE state = 'done' AND expired_at IS NOT NULL
                          AND next_allowed_at <= %s
                        ORDER BY next_allowed_at ASC, url ASC
                        LIMIT %s
                    )
                    """,
                    (at, limit),
                )
            return int(cursor.rowcount or 0)

    def revive_quarantined(self, at: datetime, limit: int | None = None) -> int:
        """Requeue blocked rows whose timestamped quarantine cooldown elapsed.

        ``Frontier.fail(blocked=True)`` stamps ``next_allowed_at`` at quarantine
        time with the registry ``blocked_recheck_s``, so revival is driven by a
        durable timestamp in Postgres exactly like the in-memory queue.
        """
        with self.db.connection() as conn:
            if limit is None:
                cursor = conn.execute(
                    """
                    UPDATE crawl_frontier SET state = 'queued', updated_at = now()
                    WHERE state = 'quarantined' AND next_allowed_at <= %s
                    """,
                    (at,),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE crawl_frontier SET state = 'queued', updated_at = now()
                    WHERE url IN (
                        SELECT url FROM crawl_frontier
                        WHERE state = 'quarantined' AND next_allowed_at <= %s
                        ORDER BY next_allowed_at ASC, url ASC
                        LIMIT %s
                    )
                    """,
                    (at, limit),
                )
            return int(cursor.rowcount or 0)

    def revive_cadence_due(
        self,
        at: datetime,
        cadence_days_by_source: Mapping[str, float],
        limit: int | None = None,
    ) -> int:
        """Requeue ``done`` rows older than their source's registry cadence.

        The cadence selection is entirely in SQL: values from the caller's
        source registry (``sources.cadence_days``) are joined to ``crawl_frontier``
        and compared against ``COALESCE(completed_at, next_allowed_at)`` (the
        legacy fallback for rows completed before completion stamping). Expired
        404 rows are excluded (``revive_expired`` owns those), revival resets
        the retry budget and clears the completion stamp so the next cycle
        starts a fresh clock. ``limit`` caps waking (oldest stamp first).
        """
        pairs = [
            (str(source_id), float(cadence))
            for source_id, cadence in cadence_days_by_source.items()
            if cadence is not None
        ]
        if not pairs:
            return 0
        values = ", ".join("(%s, %s)" for _ in pairs)
        args: list[Any] = [value for pair in pairs for value in pair]
        args.append(at)
        limit_sql = ""
        if limit is not None:
            limit_sql = " LIMIT %s"
            args.append(limit)
        sql = f"""
            WITH cadence(source_id, cadence_days) AS (VALUES {values}),
            due AS (
                SELECT cf.url
                FROM crawl_frontier cf
                JOIN cadence c ON c.source_id = COALESCE(cf.source_id, '')
                WHERE cf.state = 'done'
                  AND cf.expired_at IS NULL
                  AND COALESCE(cf.completed_at, cf.next_allowed_at)
                      <= %s - (c.cadence_days * interval '1 day')
                ORDER BY cf.next_allowed_at ASC, cf.url ASC
                {limit_sql}
            )
            UPDATE crawl_frontier cf
            SET state = 'queued', attempts = 0, completed_at = NULL, updated_at = now()
            FROM due
            WHERE cf.url = due.url
        """
        with self.db.connection() as conn:
            cursor = conn.execute(sql, tuple(args))
            return int(cursor.rowcount or 0)

    def count_by_state(self) -> dict[str, int]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT state, count(*) AS n FROM crawl_frontier GROUP BY state"
            ).fetchall()
        return {row["state"]: int(row["n"]) for row in rows}

    def update_yield(self, domain: str, url: str, pages: int, valuable_pages: float) -> None:
        """Record the valuable-page contribution of the FETCHED row ``url``.

        One frontier row is one budgeted page (``Frontier.complete`` skips
        stats when ``pages == 0`` and passes ``pages == 1`` otherwise), so
        ``yield_score`` on the fetched row holds its valuable-page weight
        (0..1). Targeting ``url`` rather than the domain's latest row keeps
        out-of-order completions accurate; only rows that cost budget receive
        a non-NULL ``yield_score`` and enter :meth:`yield_for_domain`.
        """
        if pages <= 0:
            return
        if pages != 1 or not 0.0 <= valuable_pages <= 1.0:
            # No silent clamping or fraction-summing: the frontier schema has
            # one yield column per fetched URL, so a multi-page fetch cannot be
            # represented without losing the page weight.
            raise ValueError(
                f"frontier yield requires one budgeted page and 0<=valuable_pages<=1 "
                f"per row; got pages={pages}, valuable_pages={valuable_pages}"
            )
        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE crawl_frontier SET yield_score = %s
                WHERE url = %s AND domain = %s
                """,
                (float(valuable_pages), url, domain),
            )

    def yield_for_domain(self, domain: str) -> tuple[int, float]:
        """``(budgeted_pages_fetched, valuable_pages)`` for a domain's crawl.

        The page-weighted sum over fetched rows, matching
        ``InMemoryCrawlStats``: every row with a yield stamp is one budgeted
        page and its ``yield_score`` is that page's valuable contribution.
        Unfetched, expired (404/410) and non-budgeted rows have no stamp and
        contribute neither pages nor value.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT count(*) AS n, COALESCE(sum(yield_score), 0.0) AS valuable
                FROM crawl_frontier
                WHERE domain = %s AND yield_score IS NOT NULL
                """,
                (domain,),
            ).fetchone()
        if not row:
            return 0, 0.0
        return int(row["n"]), float(row["valuable"])

    def record_tier(self, domain: str, tier: str) -> None:
        """Attribute the tier that answered to the domain's latest frontier row."""
        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE crawl_frontier SET tier_used = %s
                WHERE url = (
                    SELECT url FROM crawl_frontier WHERE domain = %s
                    ORDER BY updated_at DESC, url DESC LIMIT 1
                )
                """,
                (tier, domain),
            )

    def tier_stats(self, domain: str) -> dict[str, int]:
        """How often each fetch tier answered for a domain (ban-risk metric)."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT COALESCE(tier_used, 'none') AS tier, count(*) AS n
                FROM crawl_frontier
                WHERE domain = %s
                GROUP BY COALESCE(tier_used, 'none')
                ORDER BY tier
                """,
                (domain,),
            ).fetchall()
        return {row["tier"]: int(row["n"]) for row in rows}

    def quarantine(self, domain: str, until: datetime) -> None:
        """Set/extend a domain quarantine; an existing later deadline wins."""
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO domain_politeness (domain, quarantined_until)
                VALUES (%s, %s)
                ON CONFLICT (domain) DO UPDATE SET
                    quarantined_until = GREATEST(domain_politeness.quarantined_until,
                                                 EXCLUDED.quarantined_until)
                """,
                (domain, until),
            )

    def is_quarantined(self, domain: str, at: datetime | None = None) -> bool:
        at = at or datetime.now(UTC)
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT quarantined_until > %s AS active
                FROM domain_politeness WHERE domain = %s
                """,
                (at, domain),
            ).fetchone()
        return bool(row["active"]) if row else False

    def get_politeness(self, domain: str) -> DomainPolitenessRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM domain_politeness WHERE domain = %s", (domain,)
            ).fetchone()
        return _politeness(row) if row else None

    def upsert_politeness(self, state: DomainPolitenessRecord) -> DomainPolitenessRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO domain_politeness
                    (domain, rps, crawl_delay, robots_json, robots_fetched_at,
                     quarantined_until)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (domain) DO UPDATE SET
                    rps = EXCLUDED.rps,
                    crawl_delay = EXCLUDED.crawl_delay,
                    robots_json = EXCLUDED.robots_json,
                    robots_fetched_at = EXCLUDED.robots_fetched_at,
                    quarantined_until = EXCLUDED.quarantined_until
                RETURNING *
                """,
                (
                    state.domain,
                    state.rps,
                    state.crawl_delay,
                    _json(state.robots),
                    state.robots_fetched_at,
                    state.quarantined_until,
                ),
            ).fetchone()
        assert row is not None
        return _politeness(row)


class CrawlEnumerationRepo:
    """Durable, resumable enumeration cursors (migration 0023).

    One row per ``(source_id, seed_url)``: the adapter checkpoint on every
    walked page overwrites it (idempotent upsert), and the next cycle reads the
    incomplete rows to continue exactly where the walk stopped. ``done`` rows are
    kept as the record that a domain was fully swept or terminally skipped; a
    later recrawl starts a fresh cursor (the adapter resets a done state).
    """

    def __init__(self, database: Database) -> None:
        self.db = database

    def get(self, source_id: str, seed_url: str) -> CrawlEnumerationRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM crawl_enumeration WHERE source_id = %s AND seed_url = %s",
                (source_id, seed_url),
            ).fetchone()
        return _enumeration(row) if row else None

    def save(self, item: CrawlEnumerationUpsert) -> CrawlEnumerationRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO crawl_enumeration
                    (source_id, seed_url, state, pages_read, cursor, updated_at)
                VALUES (%s, %s, %s, %s, %s, now())
                ON CONFLICT (source_id, seed_url) DO UPDATE SET
                    state = EXCLUDED.state,
                    pages_read = EXCLUDED.pages_read,
                    cursor = EXCLUDED.cursor,
                    updated_at = now()
                RETURNING *
                """,
                (
                    item.source_id,
                    item.seed_url,
                    item.state,
                    item.pages_read,
                    _json(item.cursor),
                ),
            ).fetchone()
        assert row is not None
        return _enumeration(row)

    def list_incomplete(
        self, source_id: str | None = None, limit: int = 500
    ) -> list[CrawlEnumerationRecord]:
        """Rows a crawl still has to resume, oldest update first."""
        with self.db.connection() as conn:
            if source_id is None:
                rows = conn.execute(
                    "SELECT * FROM crawl_enumeration WHERE state <> 'done' "
                    "ORDER BY updated_at ASC, source_id, seed_url LIMIT %s",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM crawl_enumeration WHERE source_id = %s AND state <> 'done' "
                    "ORDER BY updated_at ASC, seed_url LIMIT %s",
                    (source_id, limit),
                ).fetchall()
        return [_enumeration(row) for row in rows]

    def has_incomplete(self, source_id: str | None = None) -> bool:
        """True while a cursor still has a resumable walk.

        Cursors of terminal institution domains (``planned`` or ``skipped``)
        do not count: the domain will not be walked again until a recrawl
        requeues it, so a stale ``in_progress`` row left by an older cycle is
        not pending work. Without that exclusion ``--until-drained`` never
        drains. A domain cooling down after a failed turn (``retry_after`` in
        the future, migration 0028) does not count either: the cooldown cannot
        be waited out inside a run, and the queue probe excludes it for the
        same reason, so the drain stops consistently instead of spinning.
        Seed URLs are compared by host (scheme, path and case aside): the
        cursor key is the canonical form of the same seed the queue row
        stores.
        """
        where = [
            "ce.state <> 'done'",
            "NOT EXISTS ("
            "SELECT 1 FROM institution_domains d "
            "WHERE d.state IN ('planned', 'skipped') "
            "AND lower(rtrim(split_part(d.seed_url, '/', 3), '.')) "
            "= lower(rtrim(split_part(ce.seed_url, '/', 3), '.')))",
            "NOT EXISTS ("
            "SELECT 1 FROM institution_domains d "
            "WHERE d.state = 'queued' AND d.retry_after > now() "
            "AND lower(rtrim(split_part(d.seed_url, '/', 3), '.')) "
            "= lower(rtrim(split_part(ce.seed_url, '/', 3), '.')))",
        ]
        params: list[Any] = []
        if source_id is not None:
            where.append("ce.source_id = %s")
            params.append(source_id)
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM crawl_enumeration ce WHERE " + " AND ".join(where) + " LIMIT 1",
                tuple(params),
            ).fetchone()
        return row is not None


# --------------------------------------------------------------------------- mappers


def _country(row: dict[str, Any]) -> CountryRecord:
    return CountryRecord(
        code=row["code"],
        name=row["name"],
        enabled=row["enabled"],
        currency=row["currency"],
        tier=row["tier"],
        languages=row["languages_json"] or [],
        capabilities=row["capabilities_json"],
        updated_at=row["updated_at"],
    )


def _source(row: dict[str, Any]) -> SourceRecord:
    return SourceRecord(
        id=row["id"],
        name=row["name"],
        base_url=row["base_url"],
        kind=row["kind"],
        format=row["format"],
        cadence_days=row["cadence_days"],
        trust=row["trust"],
        adapter=row["adapter"],
        enabled=row["enabled"],
        notes=row["notes"],
        requires_manual_review=row["requires_manual_review"],
        seeds=row["seeds_json"] or [],
        config=row["config_json"] or {},
        updated_at=row["updated_at"],
    )


def _entity(row: dict[str, Any]) -> EntityRecord:
    return EntityRecord.model_validate(row)


def _institution_domain(row: dict[str, Any]) -> InstitutionDomainRecord:
    return InstitutionDomainRecord.model_validate(row)


def _enumeration(row: dict[str, Any]) -> CrawlEnumerationRecord:
    return CrawlEnumerationRecord.model_validate(row)


def _document(row: dict[str, Any]) -> DocumentRecord:
    return DocumentRecord.model_validate(row)


def _politeness(row: dict[str, Any]) -> DomainPolitenessRecord:
    return DomainPolitenessRecord(
        domain=row["domain"],
        rps=row["rps"],
        crawl_delay=row["crawl_delay"],
        robots=row["robots_json"],
        robots_fetched_at=row["robots_fetched_at"],
        quarantined_until=row["quarantined_until"],
    )


def _snapshot(row: dict[str, Any]) -> SnapshotRecord:
    return SnapshotRecord(
        document_id=row["document_id"],
        sha256=row["sha256"],
        bytes_path=row["bytes_path"],
        fetched_at=row["fetched_at"],
        fetcher_tier=row["fetcher_tier"],
        content_type=row["content_type"],
        headers=row["headers_json"],
        text_sha256=row.get("text_sha256"),
        dedupe_basis=row.get("dedupe_basis"),
        id=row["id"],
    )


def _extraction(row: dict[str, Any]) -> ExtractionRecord:
    return ExtractionRecord(
        snapshot_id=row["snapshot_id"],
        tool=row["tool"],
        tool_version=row["tool_version"],
        model=row["model"],
        prompt_version=row["prompt_version"],
        # ``.get``: rows read from a pre-0033 database (or a partial select)
        # have no stamp columns; ``None`` is the honest legacy value.
        schema_name=row.get("schema_name"),
        schema_version=row.get("schema_version"),
        page_range=row["page_range"],
        text=row["text"],
        structure=row["structure_json"],
        id=row["id"],
        created_at=row["created_at"],
    )


def _section_node(row: dict[str, Any]) -> SectionNodeRecord:
    bbox = row.get("bbox_json")
    bbox = list(bbox) if bbox is not None else None
    return SectionNodeRecord(
        id=row["id"],
        document_id=row["document_id"],
        parent_id=row["parent_id"],
        node_key=row["node_key"],
        level=row["level"],
        title=row["title"],
        char_start=row["char_start"],
        char_end=row["char_end"],
        heading_char_start=row["heading_char_start"],
        heading_char_end=row["heading_char_end"],
        page_no=row["page_no"],
        bbox=bbox,
    )


def _er_audit(row: dict[str, Any]) -> ERAuditRecord:
    return ERAuditRecord(
        subject_entity_id=row["subject_entity_id"],
        candidate_entity_id=row["candidate_entity_id"],
        band=row["band"],
        score=row["score"],
        features=row["features_json"] or {},
        thresholds_version=row["thresholds_version"],
        model=row["model"],
        model_verdict=row["model_verdict"],
        model_reason=row["model_reason"],
        decided_by=row["decided_by"],
        claims_hash=row["claims_hash"],
        id=row["id"],
        created_at=row["created_at"],
    )


def _claim(row: dict[str, Any]) -> ClaimRecord:
    return ClaimRecord(
        extraction_id=row["extraction_id"],
        entity_id=row["entity_id"],
        predicate=row["predicate"],
        value=row["value_json"],
        unit=row["unit"],
        qualifier=row["qualifier_json"],
        quote=row["quote"],
        char_start=row["char_start"],
        char_end=row["char_end"],
        confidence=row["confidence"],
        observed_at=row["observed_at"],
        method=row["method"],
        superseded_by=row["superseded_by"],
        retired_at=row.get("retired_at"),
        id=row["id"],
        verification_status=row.get("verification_status") or "unverified",
        verified_by=row.get("verified_by"),
        verified_at=row.get("verified_at"),
        verification_notes=row.get("verification_notes"),
    )


def _pipeline_run(row: dict[str, Any]) -> PipelineRunRecord:
    return PipelineRunRecord(
        run_id=row["run_id"],
        stage=row["stage"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        counts=row["counts_json"] or {},
        errors=row["errors_json"] or [],
        status=row["status"],
    )


def _pipeline_run_quality(row: dict[str, Any]) -> PipelineRunQualityRecord:
    return PipelineRunQualityRecord(
        run_id=row["run_id"],
        schema_version=row["schema_version"],
        stats=row["stats_json"] or {},
        insights=row["insights_json"] or [],
        incidents=row["incidents_json"] or [],
        computed_at=row["computed_at"],
    )


def _programme(row: dict[str, Any]) -> ProgrammeRecord:
    return ProgrammeRecord.model_validate(row)


def _score(row: dict[str, Any]) -> ScoreRecord:
    return ScoreRecord(
        entity_id=row["entity_id"],
        scorer_version=row["scorer_version"],
        weights_version=row["weights_version"],
        claims_hash=row["claims_hash"],
        sub_scores=row["sub_scores_json"],
        composite=row["composite"],
        composite_lo=row["composite_lo"],
        composite_hi=row["composite_hi"],
        evidence_tier=row["evidence_tier"],
        computed_at=row["computed_at"],
        result=row.get("result_json"),
        id=row["id"],
    )


def _document_parse(row: dict[str, Any]) -> DocumentParseRecord:
    return DocumentParseRecord.model_validate(row)


# --------------------------------------------------------------------------- retries
# Shared by DocumentsRepo (document subjects) and SnapshotsRepo (snapshot
# subjects): one ledger, one backoff formula. The delay doubles per recorded
# attempt and is capped, so a permanently failing subject burns its budget in
# bounded time instead of looping. ``now()`` is the database clock: every
# process on the host agrees on the due time without trusting a local clock.


def _record_retry(
    conn: Any,
    *,
    subject_kind: RetrySubjectKind,
    subject_id: int,
    stage: RetryStage,
    reason: str | None,
    max_attempts: int,
    backoff_s: int,
    max_backoff_s: int,
) -> dict[str, Any]:
    row = conn.execute(
        """
        INSERT INTO retry_state
            (subject_kind, subject_id, stage, attempts, max_attempts,
             next_retry_at, last_reason, last_attempt_at)
        VALUES (%s, %s, %s, 1, %s, now() + make_interval(secs => %s), %s, now())
        ON CONFLICT (subject_kind, subject_id, stage) DO UPDATE SET
            attempts = retry_state.attempts + 1,
            max_attempts = EXCLUDED.max_attempts,
            next_retry_at = now() + make_interval(secs => LEAST(
                %s * power(2, retry_state.attempts), %s)),
            last_reason = EXCLUDED.last_reason,
            last_attempt_at = now(),
            -- A new failure is a host condition again: a settled verdict is
            -- re-armed, never silently kept terminal by the upsert.
            terminal = false,
            updated_at = now()
        RETURNING *
        """,
        (
            subject_kind,
            subject_id,
            stage,
            max_attempts,
            backoff_s,
            reason,
            backoff_s,
            max_backoff_s,
        ),
    ).fetchone()
    assert row is not None
    return dict(row)


def _settle_retry(
    conn: Any,
    *,
    subject_kind: RetrySubjectKind,
    subject_id: int,
    stage: RetryStage,
    reason: str | None,
) -> dict[str, Any]:
    """Upsert a terminal verdict: one row, marked settled, no new attempt.

    Idempotent by construction: a second settle updates the same row instead
    of adding an attempt (``attempts`` is untouched), so re-deciding the same
    verdict can never inflate the retry budget.
    """
    row = conn.execute(
        """
        INSERT INTO retry_state
            (subject_kind, subject_id, stage, attempts, max_attempts,
             next_retry_at, last_reason, terminal)
        VALUES (%s, %s, %s, 0, 1, now(), %s, true)
        ON CONFLICT (subject_kind, subject_id, stage) DO UPDATE SET
            terminal = true,
            last_reason = COALESCE(EXCLUDED.last_reason, retry_state.last_reason),
            updated_at = now()
        RETURNING *
        """,
        (subject_kind, subject_id, stage, reason),
    ).fetchone()
    assert row is not None
    return dict(row)


def _clear_retry(
    conn: Any, *, subject_kind: RetrySubjectKind, subject_id: int, stage: RetryStage
) -> int:
    deleted = conn.execute(
        "DELETE FROM retry_state WHERE subject_kind = %s AND subject_id = %s AND stage = %s",
        (subject_kind, subject_id, stage),
    )
    return int(getattr(deleted, "rowcount", 0) or 0)


def _get_retry(
    conn: Any, *, subject_kind: RetrySubjectKind, subject_id: int, stage: RetryStage
) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM retry_state WHERE subject_kind = %s AND subject_id = %s AND stage = %s",
        (subject_kind, subject_id, stage),
    ).fetchone()
    return dict(row) if row else None


def _clear_retry_for_document(conn: Any, document_id: int) -> None:
    """Drop every retry row a human decision supersedes (document + snapshots).

    Called inside the review action's transaction: the person's link/exclusion
    must not inherit the backoff or an exhausted budget the automation left.
    """
    conn.execute(
        "DELETE FROM retry_state WHERE (subject_kind = 'document' AND subject_id = %s) "
        "OR (subject_kind = 'snapshot' AND subject_id IN "
        "(SELECT id FROM snapshots WHERE document_id = %s))",
        (document_id, document_id),
    )
