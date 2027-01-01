"""Reusable programme materialisation: *existing* verified claims -> rows.

Materialisation used to run only inside the crawl/ingest path, so claims
discovered after a crawl — or re-verified after a prompt/scope fix — never
became programme rows and the tool could not rank anything despite holding seat
data. This module owns the single implementation of the write path: the
``programmes`` pipeline stage runs ``fmd programmes materialise``, and
``ProgrammeStage`` is the in-process wrapper; both call this module, so they
can never drift.

Contract (unchanged from the pure stage, now with an explicit plan):

* input is ``programmes.materialisation_claims()`` — only positively verified,
  unsuperseded, non-modelled claims whose entity is an institution, from
  ``role='evidence'`` documents, plus institution-scoped recognition claims
  from ``role='inventory'`` regulator directories (an institution attribute the
  regulator's inventory authoritatively states; see the repo query);
* one row per ``(institution, ER-normalised programme name)``; every set
  attribute records the claim id that produced it in ``field_sources``;
* an attribute with no claim stays ``NULL`` — nothing is invented, nothing is
  derived (semesters are not months);
* ``seats.total`` claims are refused with ``AGGREGATE_SEATS_REFUSED``: an
  aggregate is never a per-programme intake (the claim itself stays in
  ``claims``; the refusal is reported so the discard is auditable);
* idempotent and resumable: an unchanged row (same values, same claim ids in
  ``field_sources``) is *not* rewritten unless ``force=True``; a changed claim
  is reported per field via :class:`FieldChange` (old claim id -> new);
* reconciled: a stored row whose normalised name is no longer produced by the
  plan (a rename, an alias/normalisation change) is folded into the most
  similar current row of its institution with ``merge_into``. Its claims stay
  untouched; only identity field sources (programme name, recognition) are
  inherited by the survivor — attribute sources never are, so the survivor
  keeps its own draft-sourced attributes or stays honestly thin. The fold
  is recorded in the result's audit list. Two current rows are never merged,
  and a second pass merges nothing;
* thin seats are visible and chased, never invented: a plan entry with no
  ``seats`` carries the ``thin_no_seats_claim`` reason, the result counts
  ``programmes_without_seats``, and — only when a gap-fill sink is wired and
  the run is not a dry run — an in-scope seatless programme queues ONE bounded
  re-extraction request for the seats field through the existing gapfill
  queue (``gapfill_requests``: one row per (snapshot, field), pending dedupe,
  registry attempt bound, existing cooldown ledger honoured). The request
  carries a question, never a value; UNKNOWN stays UNKNOWN until a claim
  proves otherwise;
* retired: a stored row whose name is a document heading (a syllabus,
  curriculum, regulations booklet or prospectus) is not a programme at all.
  It is parked with ``in_scope=false`` and the reason
  ``document_title_not_programme_name`` (claim id and name in the audit), so
  the score gate and every ranked read path exclude it. Its claims are never
  touched, it is never folded into a real programme, and a second pass retires
  nothing;
* thin medium/affiliation are visible and chased, never invented: a plan
  entry with no medium claim carries ``thin_no_medium_claim`` and one with
  no affiliation claim carries ``thin_no_affiliation_claim`` (both counted
  on the result), and — only with a gapfill sink wired and not a dry run —
  one bounded re-extraction request per missing field is queued through
  the existing ``gapfill_requests`` queue (see
  :mod:`fmd.ingest.programme_gaps`). The row itself is unchanged: ``medium``
  and ``affiliated_university_id`` stay ``NULL`` until a claim proves them.

Nothing here reads the network or a model. ``dry_run=True`` builds and reports
the whole plan and writes nothing.
"""

from __future__ import annotations

import contextlib
import hashlib
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from difflib import SequenceMatcher
from typing import Any

from fmd.db.repositories import GapfillRequestCreate, ProgrammeCreate
from fmd.ingest.programme_gaps import (
    AFFILIATION_THIN_REASON,
    MEDIUM_THIN_REASON,
    MediumAffiliationGapCounts,
    queue_medium_affiliation_gapfill,
)
from fmd.ingest.programmes import (
    AGGREGATE_SEATS_REFUSED,
    ATTRIBUTE_FIELDS,
    DOCUMENT_TITLE_REFUSED,
    DUPLICATE_PROGRAMME_MERGED,
    ProgrammeDraft,
    ProgrammeMapping,
    field_for_predicate_map,
    merge_inheritable_predicates,
    programme_drafts,
)
from fmd.orchestrate.ledger import RunSummary
from fmd.programmes.normalise import document_title_token, name_claim_id
from fmd.score.insights import SEATS_THIN_REASON

#: The seat-matrix schema field/predicate a seatless programme lacks. The
#: field name is the ``seat_matrix`` family field (``fmd.extract.schemas``);
#: the predicate is the canonical intake predicate the mapping consumes.
SEATS_GAP_FIELD = "intake"
SEATS_GAP_PREDICATE = "seats.intake"

#: Reason recorded when a stored row's normalised name is no longer in the
#: plan's current set and it is folded into the most similar current row.
STALE_PROGRAMME_MERGED = "stale_programme_name_merged"

#: Reason recorded (and added to ``review_reasons``) when a stored row has no
#: current draft entry and no fold target: the institution produced no draft
#: this run (or no similar current row exists), so the stored row cannot be
#: folded anywhere. It is parked ``needs_review`` — never folded without a
#: target, never deleted — which gates it from scoring exactly like every
#: other review row. A second pass finds it already parked and does nothing.
STALE_NO_CURRENT_ENTRY = "stale_no_current_entry"

#: Reason recorded (and added to ``review_reasons``) when the most similar
#: current row for a stale stored row scores below the registry fold-ratio
#: floor (``stale_fold_min_ratio``): the likely survivor is not similar
#: enough to fold into, so the row is parked exactly like a no-target orphan
#: — ``needs_review`` + this reason, never folded, never deleted.
STALE_BELOW_FOLD_THRESHOLD = "stale_below_fold_threshold"


@dataclass(frozen=True)
class FieldChange:
    """One attribute whose proving claim changed (old claim id -> new)."""

    field: str
    old_claim_id: str | None
    new_claim_id: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "old_claim_id": self.old_claim_id,
            "new_claim_id": self.new_claim_id,
        }


@dataclass(frozen=True)
class AggregateRefusal:
    """An aggregate ``seats.total`` claim seen and refused (never an intake)."""

    claim_id: str
    institution_id: int | None
    value: Any
    reason: str = AGGREGATE_SEATS_REFUSED

    def as_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "institution_id": self.institution_id,
            "value": self.value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ProgrammePlanEntry:
    """One (institution, normalised name) row: the plan and what was written."""

    institution_id: int
    normalised_name: str
    name: str
    action: str  # create | update | unchanged
    changed_fields: tuple[FieldChange, ...]
    field_sources: Mapping[str, str]
    seats: int | None
    needs_review: bool
    review_reasons: tuple[str, ...]
    #: Medium/affiliation outcome for this row (``None`` = UNKNOWN, never
    #: ``""``/0). The affiliation *name* is kept beside the resolved id so
    #: "no affiliation claim" (thin) stays distinct from "claim present but
    #: unresolved" (``needs_review``, ``affiliated_university_unresolved``).
    medium: str | None = None
    affiliated_university_name: str | None = None
    affiliated_university_id: int | None = None
    existing_id: int | None = None
    record_id: int | None = None
    written: bool = False
    forced: bool = False
    #: The repo object returned by ``upsert()`` (a ProgrammeRecord for the real
    #: repo). Kept out of ``as_dict`` — it is for the caller's loop, not JSON.
    record: Any | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "institution_id": self.institution_id,
            "normalised_name": self.normalised_name,
            "name": self.name,
            "action": self.action,
            "changed_fields": [change.as_dict() for change in self.changed_fields],
            "field_sources": dict(self.field_sources),
            "seats": self.seats,
            "seats_reason": SEATS_THIN_REASON if self.seats is None else None,
            "medium": self.medium,
            "medium_reason": MEDIUM_THIN_REASON if self.medium is None else None,
            "affiliated_university_id": self.affiliated_university_id,
            "affiliation_reason": (
                AFFILIATION_THIN_REASON if self.affiliated_university_name is None else None
            ),
            "needs_review": self.needs_review,
            "review_reasons": list(self.review_reasons),
            "existing_id": self.existing_id,
            "record_id": self.record_id,
            "written": self.written,
            "forced": self.forced,
        }


@dataclass(frozen=True)
class EvidenceCompleteness:
    """How much of a programme's evidence base is actually present.

    ``backed_fields`` counts the six materialisation attribute fields (name,
    credential level, sanctioned intake, aggregate, duration, internship
    months) that at least one eligible claim proves — the aggregate counts as
    *evidence present* even though it is never stored on the row.
    ``components_backed`` counts the scoring components (from the predicate
    registry) that at least one eligible claim feeds.
    """

    fields_backed: int
    fields_total: int
    backed_fields: tuple[str, ...]
    components_backed: tuple[str, ...]
    components_total: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "fields_backed": self.fields_backed,
            "fields_total": self.fields_total,
            "backed_fields": list(self.backed_fields),
            "components_backed": list(self.components_backed),
            "components_total": self.components_total,
        }


@dataclass(frozen=True)
class MaterialiseResult:
    """The full plan (and, without ``dry_run``, the written outcome)."""

    claims: int
    entries: tuple[ProgrammePlanEntry, ...]
    created: int
    updated: int
    unchanged: int
    written: int
    dry_run: bool
    rejected: tuple[dict[str, Any], ...] = ()
    aggregates_refused: tuple[AggregateRefusal, ...] = ()
    drafts: tuple[ProgrammeDraft, ...] = field(default=())
    #: Rows folded into a survivor this pass (synonym duplicates and stale
    #: keys); a dry run reports the planned folds.
    merged: int = 0
    #: Rows parked as document-title rows this pass (a dry run reports the
    #: planned retirements). A retired row is out of scoping forever: never
    #: scored, never ranked, never merged into a real programme.
    retired: int = 0
    #: Stored rows with no current draft entry and no fold target, parked
    #: ``needs_review`` with ``stale_no_current_entry`` this pass (a dry run
    #: reports the planned parks). Parked rows are kept, never folded without
    #: a target and never deleted; a second pass parks nothing more.
    parked: int = 0
    #: Plan entries with no medium claim (``medium_reason=thin_no_medium_claim``):
    #: counted explicitly so a medium-less run is visible in the stage ledger
    #: instead of looking complete. UNKNOWN is a count, never a value.
    programmes_without_medium: int = 0
    #: Plan entries with no affiliation claim
    #: (``affiliation_reason=thin_no_affiliation_claim``). A present but
    #: unresolved affiliation name is not counted here: it already carries
    #: ``needs_review``/``affiliated_university_unresolved``.
    programmes_without_affiliation: int = 0
    #: Bounded gapfill requests actually queued this run for the medium
    #: field (``queued_now``): a pending/cooled/exhausted pair queues
    #: nothing and is counted as skipped instead.
    medium_gapfill_queued: int = 0
    medium_gapfill_skipped: int = 0
    affiliation_gapfill_queued: int = 0
    affiliation_gapfill_skipped: int = 0
    #: One audit entry per stored row that was folded (or kept because it had
    #: no current row to fold into) or retired, with ids, names, reason and
    #: repo stats.
    reconciliations: tuple[dict[str, Any], ...] = ()
    #: Plan entries with no seats claim (``seats_reason=thin_no_seats_claim``):
    #: counted explicitly so a seatless-shell run is visible in the stage
    #: ledger instead of looking complete. UNKNOWN is a count, never a value.
    programmes_without_seats: int = 0
    #: Bounded gapfill requests actually queued this run (``queued_now``):
    #: a pending/cooled/exhausted pair queues nothing and is not counted here.
    seats_gapfill_queued: int = 0
    #: Seatless in-scope programmes skipped by the gapfill bounds this run
    #: (inside a cooldown, no anchor snapshot, or already queued this run).
    seats_gapfill_skipped: int = 0

    @property
    def ok(self) -> bool:
        return True  # materialisation refuses rather than fails; a run always plans

    def as_dict(self) -> dict[str, Any]:
        return {
            "claims": self.claims,
            "created": self.created,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "written": self.written,
            "dry_run": self.dry_run,
            "entries": [entry.as_dict() for entry in self.entries],
            "rejected": list(self.rejected),
            "aggregates_refused": [refusal.as_dict() for refusal in self.aggregates_refused],
            "merged": self.merged,
            "retired": self.retired,
            "parked": self.parked,
            "programmes_without_seats": self.programmes_without_seats,
            "seats_gapfill_queued": self.seats_gapfill_queued,
            "seats_gapfill_skipped": self.seats_gapfill_skipped,
            "programmes_without_medium": self.programmes_without_medium,
            "programmes_without_affiliation": self.programmes_without_affiliation,
            "medium_gapfill_queued": self.medium_gapfill_queued,
            "medium_gapfill_skipped": self.medium_gapfill_skipped,
            "affiliation_gapfill_queued": self.affiliation_gapfill_queued,
            "affiliation_gapfill_skipped": self.affiliation_gapfill_skipped,
            "reconciliations": [dict(entry) for entry in self.reconciliations],
        }


# ------------------------------------------------------------------ helpers


def programme_create_from_draft(draft: ProgrammeDraft) -> ProgrammeCreate:
    """The persisted payload for one draft (moved verbatim from the stage)."""
    return ProgrammeCreate(
        institution_id=draft.institution_id,
        name=draft.name,
        credential_level=draft.credential_level,
        duration_months=draft.duration_months,
        internship_months=draft.internship_months,
        affiliated_university_id=draft.affiliated_university_id,
        recognition_status=draft.recognition_status,
        seats=draft.seats,
        medium=draft.medium,
        normalised_name=draft.normalised_name,
        field_sources=dict(draft.field_sources),
        needs_review=draft.needs_review,
        review_reasons=list(draft.review_reasons),
        source_family=draft.source_family,
        in_scope=draft.in_scope,
        scope_reason=draft.scope_reason,
        scope_tier=draft.scope_tier,  # type: ignore[arg-type]
        scope_evidence=list(draft.scope_evidence),
        scope_model=draft.scope_model,
        scope_prompt_version=draft.scope_prompt_version,
        scope_cached=draft.scope_cached,
    )


def _resolve_institution_fn(entities: Any | None):
    """Entity resolver over a duck-typed EntitiesRepo (``get`` + ``kind``)."""
    if entities is None:
        return None
    getter = getattr(entities, "get", None)

    def resolve(entity_id: int) -> Any | None:
        entity = getter(entity_id) if getter is not None else None
        if entity is None or getattr(entity, "kind", None) != "institution":
            return None
        return entity

    return resolve


def _resolve_university_fn(entities: Any | None):
    """Affiliating-university resolver: exact name first, then ER-normalised."""
    if entities is None:
        return lambda name: None

    def resolve(name: str | None) -> int | None:
        if not name:
            return None
        entity = None
        finder = getattr(entities, "find", None)
        if finder is not None:
            entity = finder("institution", name)
        if entity is None:
            from fmd.er.normalise import normalise_name

            normalised_finder = getattr(entities, "find_normalised", None)
            if normalised_finder is not None:
                entity = normalised_finder("institution", normalise_name(name).text)
        return getattr(entity, "id", None) if entity is not None else None

    return resolve


def _existing_row(programmes: Any, institution_id: int, normalised_name: str) -> Any | None:
    """The stored row for one (institution, normalised name) key, if any.

    Repos without a key lookup (older fakes) fall back to a scan; a repo with
    neither reports "unknown", which is treated as changed so a write is never
    silently skipped on the strength of a missing lookup.
    """
    finder = getattr(programmes, "get_by_key", None)
    if callable(finder):
        return finder(institution_id, normalised_name)
    lister = getattr(programmes, "list_for_institution", None)
    if callable(lister):
        for row in lister(institution_id):
            if getattr(row, "normalised_name", None) == normalised_name:
                return row
    return None


def _scope_content(payload: ProgrammeCreate) -> tuple[Any, ...]:
    """The scoping decision's *content*, without its timestamp."""
    return (
        payload.in_scope,
        payload.scope_reason,
        payload.scope_tier,
        tuple(payload.scope_evidence or ()),
        payload.scope_model,
        payload.scope_prompt_version,
        payload.scope_cached,
    )


def _with_decided_at(payload: ProgrammeCreate, *, existing: Any | None) -> ProgrammeCreate:
    """Stamp ``scope_decided_at`` only when the decision itself is new.

    A fresh decision (new row, or content that differs from the stored row)
    gets ``now``; an unchanged decision keeps the stored timestamp so a rerun
    of an unchanged corpus writes nothing.
    """
    if payload.scope_tier is None:
        return payload
    if existing is not None and _scope_content(payload) == _scope_content(existing):
        return payload.model_copy(update={"scope_decided_at": existing.scope_decided_at})
    return payload.model_copy(update={"scope_decided_at": datetime.now(UTC)})


_AFFILIATION_COLUMN = "affiliated_university"

#: Metadata, not content: when a row is otherwise unchanged, its
#: ``scope_decided_at`` must not tick on every run (that would break
#: idempotence), so the value-comparison safety net skips it.
_METADATA_COLUMNS = frozenset({"field_sources", "scope_decided_at"})


def _changed_fields(
    existing: Any,
    payload: ProgrammeCreate,
    field_for_predicate: Mapping[str, str],
) -> tuple[FieldChange, ...]:
    """Fields whose proving claim (or value) differs from the stored row.

    Primary signal: the predicate-keyed ``field_sources`` claim ids. Safety
    net: a direct column comparison catches value changes that keep the same
    claim id (an alias-table rename, a re-resolved affiliation).
    """
    changes: list[FieldChange] = []
    old_sources = dict(getattr(existing, "field_sources", {}) or {})
    new_sources = dict(payload.field_sources or {})
    for predicate in sorted(set(old_sources) | set(new_sources)):
        old_id = old_sources.get(predicate)
        new_id = new_sources.get(predicate)
        if old_id != new_id:
            changes.append(
                FieldChange(field_for_predicate.get(predicate, predicate), old_id, new_id)
            )
    old_view = existing.model_dump(exclude={"id", "created_at"})
    new_view = payload.model_dump()
    for column in sorted(set(old_view) | set(new_view)):
        if column in _METADATA_COLUMNS or column not in old_view or column not in new_view:
            continue
        if old_view[column] != new_view[column]:
            name = _AFFILIATION_COLUMN if column == "affiliated_university_id" else column
            if not any(change.field == name for change in changes):
                changes.append(FieldChange(name, None, None))
    return tuple(changes)


def component_index(predicates: Any) -> dict[str, str]:
    """Predicate -> scoring component, from the committed registry.

    Accepts the typed ``PredicatesConfig`` (or anything with ``.predicates`` /
    ``.aliases`` mappings). Declared aliases resolve to their canonical
    predicate's component. Unknown predicates contribute nothing — the same
    "reported, never guessed" rule the scorer applies.
    """
    if predicates is None:
        return {}
    rules = getattr(predicates, "predicates", None) or {}
    aliases = getattr(predicates, "aliases", None) or {}
    index: dict[str, str] = {}
    for name, rule in rules.items():
        component = getattr(rule, "component", None)
        if component:
            index[str(name)] = str(component)
    for alias, canonical in dict(aliases).items():
        if str(canonical) in index:
            index[str(alias)] = index[str(canonical)]
    return index


def evidence_completeness(
    claims: Sequence[Any],
    mapping: ProgrammeMapping,
    predicates: Any = None,
) -> EvidenceCompleteness:
    """Evidence completeness for one institution's eligible claims.

    ``claims`` are the materialisation-eligible claims *of one institution*
    (``programmes.materialisation_claims()`` rows already carry the filters).
    """
    bridge = field_for_predicate_map(mapping)
    backed: dict[str, str] = {}
    components: set[str] = set()
    index = component_index(predicates)
    for claim in claims:
        predicate = str(_get(claim, "predicate", "") or "")
        claim_id = str(_get(claim, "id", "") or "")
        attribute = bridge.get(predicate)
        if attribute is not None and attribute not in backed:
            backed[attribute] = claim_id
        component = index.get(predicate)
        if component:
            components.add(component)
    # credential_level is classified from the name claim, never claimed on its
    # own: it is backed exactly when the name is.
    if "name" in backed:
        backed.setdefault("credential_level", backed["name"])
    ordered = tuple(name for name in ATTRIBUTE_FIELDS if name in backed)
    return EvidenceCompleteness(
        fields_backed=len(ordered),
        fields_total=len(ATTRIBUTE_FIELDS),
        backed_fields=ordered,
        components_backed=tuple(sorted(components)),
        components_total=len(set(index.values())),
    )


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _seats_gap_id(snapshot_id: int, extraction_id: int) -> str:
    """The gapfill stage's stable id formula (``Gap.gap_id``), seats field."""

    key = f"{snapshot_id}:{extraction_id}:{SEATS_GAP_FIELD}:None"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _queue_seats_gapfill(
    *,
    drafts: Sequence[ProgrammeDraft],
    entries: Sequence[ProgrammePlanEntry],
    claims: Sequence[Any],
    mapping: ProgrammeMapping,
    requests: Any,
    cooldowns: Any | None,
    max_attempts: int,
) -> tuple[int, int]:
    """Queue one bounded seats re-extraction per seatless in-scope programme.

    Anchor: the snapshot/extraction that proved the programme's name — the
    document this institution's programme evidence came from. The request
    goes through the existing ``gapfill_requests`` queue only: one row per
    (snapshot, field), a pending row dedupes every later cycle, the registry
    attempt bound caps re-queues, and a pair inside the existing cooldown
    ledger is left alone until its backoff expires. Out-of-scope programmes
    get no request (their seats cannot be scored until a human scopes them
    in). Returns ``(queued_now, skipped)``.
    """

    claims_by_id = {int(_get(claim, "id", 0) or 0): claim for claim in claims}
    cooled: set[tuple[int, str]] = set()
    cooled_pairs = getattr(cooldowns, "cooled_pairs", None)
    if callable(cooled_pairs):
        cooled = {(int(snapshot), str(field)) for snapshot, field in cooled_pairs()}
    queued = skipped = 0
    seen: set[tuple[int, str]] = set()
    for draft, entry in zip(drafts, entries, strict=False):
        if entry.seats is not None or not draft.in_scope:
            continue
        name_claim_id = None
        for predicate in mapping.name_predicates:
            value = entry.field_sources.get(predicate)
            if value:
                name_claim_id = int(value)
                break
        anchor = claims_by_id.get(name_claim_id) if name_claim_id is not None else None
        snapshot_id = _get(anchor, "snapshot_id") if anchor is not None else None
        extraction_id = _get(anchor, "extraction_id") if anchor is not None else None
        document_id = _get(anchor, "document_id") if anchor is not None else None
        if snapshot_id is None or extraction_id is None or document_id is None:
            skipped += 1
            continue
        pair = (int(snapshot_id), SEATS_GAP_FIELD)
        if pair in seen or pair in cooled:
            skipped += 1
            continue
        seen.add(pair)
        family = (
            _text_value(_get(anchor, "extraction_family"))
            or _text_value(_get(anchor, "document_family"))
            or draft.source_family
        )
        record = requests.create(
            GapfillRequestCreate(
                gap_id=_seats_gap_id(int(snapshot_id), int(extraction_id)),
                snapshot_id=int(snapshot_id),
                extraction_id=int(extraction_id),
                document_id=int(document_id),
                entity_id=entry.institution_id,
                family=family,
                field=SEATS_GAP_FIELD,
                predicate=SEATS_GAP_PREDICATE,
                question=(
                    f"What is the sanctioned intake (seats.intake) for programme "
                    f"{entry.name!r} at this institution? Answer only from this "
                    "document; abstain when it does not state it."
                ),
                hint=f"programme {entry.name!r} materialised without seats ({SEATS_THIN_REASON})",
            ),
            max_attempts=max_attempts,
        )
        if getattr(record, "queued_now", False):
            queued += 1
        else:
            # Already pending (or attempts spent): created once, not per cycle.
            skipped += 1
    return queued, skipped


def _text_value(value: Any) -> str:
    return " ".join(str(value or "").split())


def _seats_gapfill_sink(database: Any) -> tuple[Any | None, Any | None, int]:
    """The existing gapfill queue + cooldowns for a DB-backed run, or inert.

    Only a database with a real ``connection()`` gets a sink (the same guard
    the scoper uses); fakes and offline runs materialise exactly as before.
    The attempt bound is the registry's (``config/gapfill.yaml``), loaded
    fail-fast — no invented bound, no silent downgrade.
    """

    if database is None or not callable(getattr(database, "connection", None)):
        return None, None, 1
    from fmd.db.repositories import GapfillCooldownsRepo, GapfillRequestsRepo
    from fmd.gapfill.config import load_gapfill_config

    max_attempts = load_gapfill_config().budgets.max_attempts_per_field
    return GapfillRequestsRepo(database), GapfillCooldownsRepo(database), max_attempts


# ----------------------------------------------------------------- entrypoint


def materialise_programmes(
    programmes: Any,
    entities: Any | None = None,
    mapping: ProgrammeMapping | None = None,
    *,
    scoper: Any | None = None,
    dry_run: bool = False,
    force: bool = False,
    gapfill_requests: Any | None = None,
    gapfill_cooldowns: Any | None = None,
    gapfill_max_attempts: int = 1,
) -> MaterialiseResult:
    """Materialise programme rows from the repo's existing verified claims.

    ``programmes`` needs ``materialisation_claims()`` and ``upsert()`` (the
    :class:`~fmd.db.repositories.ProgrammesRepo` interface; test fakes use the
    same two methods). ``entities`` is an optional duck-typed EntitiesRepo for
    institution resolution and affiliation linking. ``scoper`` is the optional
    W9 three-tier scoping service: when present every draft is scoped
    (rule → semantic → manual) before it is written; when absent drafts keep
    the pre-W9 defaults. ``dry_run`` writes nothing; ``force`` rewrites rows
    that would otherwise be left untouched.
    """
    mapping = mapping or ProgrammeMapping.from_params(None)
    stream = getattr(programmes, "iter_materialisation_claims", None)
    fetch = getattr(programmes, "materialisation_claims", None)
    field_for_predicate = field_for_predicate_map(mapping)
    resolve_institution = _resolve_institution_fn(entities)

    if callable(stream):
        # CR-66: SQL-side grouped reads hold one institution's claims at a
        # time; only name claims (the gap-fill anchors) are retained after
        # drafting, instead of every claim in the corpus.
        drafts: list[ProgrammeDraft] = []
        rejected: list[dict[str, Any]] = []
        claims_count = 0
        anchor_claims: dict[int, Any] = {}
        for _entity_id, entity_claims in stream(
            inventory_evidence_predicates=mapping.institution_recognition_predicates
        ):
            claims_count += len(entity_claims)
            group_drafts, group_rejected = programme_drafts(
                entity_claims,
                mapping,
                resolve_institution=resolve_institution,
                scoper=scoper,
            )
            drafts.extend(group_drafts)
            rejected.extend(group_rejected)
            for claim in entity_claims:
                if _get(claim, "predicate") in mapping.name_predicates:
                    anchor_claims[int(_get(claim, "id", 0) or 0)] = claim
        claims: list[Any] = list(anchor_claims.values())
    else:
        claims = (
            list(
                fetch(inventory_evidence_predicates=mapping.institution_recognition_predicates)
                or []
            )
            if callable(fetch)
            else []
        )
        claims_count = len(claims)
        drafts, rejected = programme_drafts(
            claims,
            mapping,
            resolve_institution=resolve_institution,
            scoper=scoper,
        )
    aggregates_refused = tuple(
        AggregateRefusal(
            claim_id=str(entry.get("claim_id", "")),
            institution_id=entry.get("institution_id"),
            value=entry.get("value"),
        )
        for entry in rejected
        if entry.get("reason") == AGGREGATE_SEATS_REFUSED
    )

    resolve_university = _resolve_university_fn(entities)
    entries: list[ProgrammePlanEntry] = []
    created = updated = unchanged = written = 0
    #: A repo without any key lookup (legacy fakes, pre-0006 callers) cannot
    #: know whether a row exists before writing; those always write and derive
    #: create-vs-update from the upsert's own flag — the crawl-path semantics.
    lookup_available = callable(getattr(programmes, "get_by_key", None)) or callable(
        getattr(programmes, "list_for_institution", None)
    )
    #: (institution, normalised name) -> the row id this run wrote or found.
    #: The synonym fold below uses it to merge a stale duplicate into its
    #: survivor.
    record_ids: dict[tuple[int, str], int] = {}
    for draft in drafts:
        resolved = draft.with_affiliation(resolve_university(draft.affiliated_university_name))
        payload = programme_create_from_draft(resolved)
        payload = _with_decided_at(payload, existing=None)
        existing = (
            _existing_row(programmes, resolved.institution_id, resolved.normalised_name)
            if lookup_available
            else None
        )
        if existing is not None:
            payload = _with_decided_at(payload, existing=existing)
        existing_id = getattr(existing, "id", None) if existing is not None else None
        changes = (
            _changed_fields(existing, payload, field_for_predicate) if existing is not None else ()
        )
        action = "create" if existing is None else ("update" if changes else "unchanged")
        forced = force and action == "unchanged"
        will_write = action != "unchanged" or forced
        record: Any | None = None
        record_id = None
        if not will_write:
            unchanged += 1
        elif dry_run:
            # Plan only: a create or a rewrite (changed or forced), no write.
            written += 1
            if action == "create":
                created += 1
            else:
                updated += 1
        else:
            record, upsert_created = programmes.upsert(payload)
            record_id = getattr(record, "id", None)
            written += 1
            if not lookup_available:
                # No lookup: trust the upsert's own create/update flag.
                action = "create" if upsert_created else "update"
            if action == "create":
                created += 1
            else:
                # A changed row, or a forced rewrite of an unchanged one.
                updated += 1
        entries.append(
            ProgrammePlanEntry(
                institution_id=resolved.institution_id,
                normalised_name=resolved.normalised_name,
                name=resolved.name,
                action=action,
                changed_fields=changes,
                field_sources=dict(resolved.field_sources),
                seats=resolved.seats,
                medium=resolved.medium,
                affiliated_university_name=resolved.affiliated_university_name,
                affiliated_university_id=resolved.affiliated_university_id,
                needs_review=resolved.needs_review,
                review_reasons=resolved.review_reasons,
                existing_id=existing_id,
                record_id=record_id,
                written=will_write and not dry_run,
                forced=forced,
                record=record,
            )
        )
        row_id = record_id if record_id is not None else existing_id
        if row_id is not None:
            record_ids[(resolved.institution_id, resolved.normalised_name)] = int(row_id)

    #: Rows the synonym fold already folded (or planned to, in a dry run): the
    #: stale-key pass must not count the same row twice while a dry run keeps
    #: it in the table.
    folded_ids: set[int] = set()
    retired, retirement_audit, title_ids = _retire_document_title_rows(
        programmes, mapping, dry_run=dry_run
    )
    merged = _fold_existing_duplicates(
        programmes,
        rejected,
        record_ids,
        lookup_available=lookup_available,
        dry_run=dry_run,
        folded_ids=folded_ids,
        skip_ids=title_ids,
        mapping=mapping,
    )
    stale_merged, reconciliations, parked = _reconcile_stale_rows(
        programmes,
        entries,
        record_ids,
        lookup_available=lookup_available,
        dry_run=dry_run,
        skip_ids=folded_ids | title_ids,
        mapping=mapping,
    )

    programmes_without_seats = sum(1 for entry in entries if entry.seats is None)
    seats_gapfill_queued = 0
    seats_gapfill_skipped = 0
    if gapfill_requests is not None and not dry_run:
        seats_gapfill_queued, seats_gapfill_skipped = _queue_seats_gapfill(
            drafts=drafts,
            entries=entries,
            claims=claims,
            mapping=mapping,
            requests=gapfill_requests,
            cooldowns=gapfill_cooldowns,
            max_attempts=gapfill_max_attempts,
        )
    programmes_without_medium = sum(1 for entry in entries if entry.medium is None)
    programmes_without_affiliation = sum(
        1 for entry in entries if entry.affiliated_university_name is None
    )
    gap_counts = MediumAffiliationGapCounts()
    if gapfill_requests is not None and not dry_run:
        gap_counts = queue_medium_affiliation_gapfill(
            drafts=drafts,
            entries=entries,
            claims=claims,
            mapping=mapping,
            requests=gapfill_requests,
            cooldowns=gapfill_cooldowns,
            max_attempts=gapfill_max_attempts,
        )

    return MaterialiseResult(
        claims=claims_count,
        entries=tuple(entries),
        created=created,
        updated=updated,
        unchanged=unchanged,
        written=written,
        dry_run=dry_run,
        rejected=tuple(rejected),
        aggregates_refused=aggregates_refused,
        drafts=tuple(drafts),
        merged=merged + stale_merged,
        retired=retired,
        parked=parked,
        programmes_without_medium=programmes_without_medium,
        programmes_without_affiliation=programmes_without_affiliation,
        medium_gapfill_queued=gap_counts.medium_queued,
        medium_gapfill_skipped=gap_counts.medium_skipped,
        affiliation_gapfill_queued=gap_counts.affiliation_queued,
        affiliation_gapfill_skipped=gap_counts.affiliation_skipped,
        reconciliations=tuple(retirement_audit + reconciliations),
        programmes_without_seats=programmes_without_seats,
        seats_gapfill_queued=seats_gapfill_queued,
        seats_gapfill_skipped=seats_gapfill_skipped,
    )


def _fold_existing_duplicates(
    programmes: Any,
    rejected: list[dict[str, Any]],
    record_ids: Mapping[tuple[int, str], int],
    *,
    lookup_available: bool,
    dry_run: bool,
    folded_ids: set[int] | None = None,
    skip_ids: set[int] | None = None,
    mapping: ProgrammeMapping | None = None,
) -> int:
    """Merge rows a synonym adjudication folded into a survivor.

    New duplicates can no longer be written (the drafts are already folded),
    but a row materialised before the synonym group existed is still in the
    database and still blocks scoring as ``needs_review``. It is a derived view
    of the same claims, so it is folded into the survivor (``merge_into`` moves
    cost items and deletes the row; claims are untouched) and the audit entry
    records what was deleted. A dry run reports the plan only. When no stored
    row exists for the pair, the audit entry is suppressed entirely (no
    ``nothing_to_fold`` echo on every later pass); when a row exists but the
    fold is declined, ``nothing_to_fold`` stays audited.
    """
    merge_into = getattr(programmes, "merge_into", None)
    merged = 0
    suppressed: set[int] = set()
    for entry in rejected:
        if entry.get("reason") != DUPLICATE_PROGRAMME_MERGED:
            continue
        duplicate = (
            _existing_row(programmes, int(entry["entity_id"]), entry["normalised_name"])
            if lookup_available
            else None
        )
        if duplicate is None:
            # No stored row exists for this pair (already folded on an earlier
            # pass, or never written): emit no audit line at all. A second
            # pass must be silent, not a repeating ``nothing_to_fold`` echo.
            # The entry is removed below; the merged counter is untouched
            # (a suppressed entry was never counted as merged).
            suppressed.add(id(entry))
            continue
        if skip_ids and int(duplicate.id) in skip_ids:
            # A document-title row is retired, never folded into a programme.
            entry["merge"] = "skipped_document_title"
            continue
        kept_id = record_ids.get((int(entry["entity_id"]), entry["merged_into_normalised_name"]))
        if dry_run:
            # The survivor may itself be a planned create: the ids do not exist
            # yet, but the fold is exactly what a real run would do.
            entry["merge"] = "planned"
            merged += 1
            if folded_ids is not None:
                folded_ids.add(int(duplicate.id))
            continue
        if kept_id is None or int(duplicate.id) == kept_id:
            entry["merge"] = "nothing_to_fold"
            continue
        if not callable(merge_into):
            entry["merge"] = "unsupported_by_repo"
            continue
        entry["merged_rows"] = merge_into(
            int(duplicate.id),
            kept_id,
            inheritable_predicates=merge_inheritable_predicates(
                mapping or ProgrammeMapping.from_params(None)
            ),
        )
        entry["merge"] = "folded"
        merged += 1
        if folded_ids is not None:
            folded_ids.add(int(duplicate.id))
    if suppressed:
        rejected[:] = [entry for entry in rejected if id(entry) not in suppressed]
    return merged


def _retire_document_title_rows(
    programmes: Any,
    mapping: ProgrammeMapping,
    *,
    dry_run: bool,
) -> tuple[int, list[dict[str, Any]], set[int]]:
    """Park stored rows whose name is a document heading, not a programme.

    A row materialised from a syllabus/curriculum/regulations heading
    (drained13ad: "SYLLABUS FOR DMLT COURSE", "B.Sc(MLT) Syllabus 2018-2019")
    is not a programme. It is retired with ``in_scope=false`` and
    ``scope_reason=document_title_not_programme_name`` - the existing
    out-of-scope audit mechanism - so the score gate and every ranked read path
    exclude it without a parallel state. The row and its claims stay for audit;
    nothing is deleted and no claim is touched.

    A row a human decided (``scope_tier='manual'``) is never overridden, and an
    already-retired row is skipped: a second pass retires nothing. Returns the
    retired count, the audit entries (reason, claim id, name) and *every*
    document-title row id - the ids are excluded from the stale-key fold,
    which would otherwise merge the row into a real programme.
    """
    lister = getattr(programmes, "list_all", None)
    if not callable(lister):
        return 0, [], set()
    updater = getattr(programmes, "update_scope", None)
    retired = 0
    audit: list[dict[str, Any]] = []
    title_ids: set[int] = set()
    for row in lister():
        name = str(getattr(row, "name", "") or "")
        token = document_title_token(name)
        if token is None:
            continue
        row_id = int(row.id)
        title_ids.add(row_id)
        if getattr(row, "scope_tier", None) == "manual":
            continue
        if (
            getattr(row, "in_scope", True) is False
            and getattr(row, "scope_reason", None) == DOCUMENT_TITLE_REFUSED
            and not getattr(row, "needs_review", False)
        ):
            continue
        claim_id = name_claim_id(getattr(row, "field_sources", None) or {}, mapping.name_predicates)
        entry: dict[str, Any] = {
            "institution_id": int(row.institution_id),
            "reason": DOCUMENT_TITLE_REFUSED,
            "programme_id": row_id,
            "name": name,
            "normalised_name": getattr(row, "normalised_name", None),
            "document_title_token": token,
            "claim_id": claim_id,
        }
        if dry_run:
            entry["retire"] = "planned"
            retired += 1
        elif not callable(updater):
            entry["retire"] = "unsupported_by_repo"
        else:
            updater(
                row_id,
                in_scope=False,
                scope_reason=DOCUMENT_TITLE_REFUSED,
                scope_tier="rule",
                scope_evidence=[f"claim {claim_id}: {name}" if claim_id else name],
                scope_model=None,
                scope_prompt_version=None,
                scope_cached=False,
                needs_review=False,
                review_reasons=[],
                scope_decided_at=datetime.now(UTC),
            )
            entry["retire"] = "retired"
            retired += 1
        audit.append(entry)
    return retired, audit, title_ids


def _canonical_entry(stale_name: str, entries: Sequence[ProgrammePlanEntry]) -> ProgrammePlanEntry:
    """The current row a stale key most likely renamed into.

    Name similarity is the only discriminating signal the plan holds:
    ``field_sources`` overlap is not (entity-level claims are shared by every
    programme of one institution). Deterministic: highest ratio, then key.
    """
    entry, _ratio = _canonical_entry_with_ratio(stale_name, entries)
    return entry


class _NameCandidateIndex:
    """Exact upper-bound index for SequenceMatcher ratio over normalised names.

    ``SequenceMatcher.ratio()`` is ``2*M/(len(a)+len(b))`` where ``M`` is the
    number of matched characters. ``M`` can never exceed the character
    multiset intersection of the two strings, so ``2*intersection/(len(a)+len(b))``
    is a sound upper bound. Indexing entry character counts lets us order
    candidates by that bound without a pairwise scan over every programme.
    """

    def __init__(self, entries: Sequence[ProgrammePlanEntry]) -> None:
        self.entries = list(entries)
        self.names = [item.normalised_name for item in self.entries]
        self.lengths = [len(name) for name in self.names]
        self.by_char: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, name in enumerate(self.names):
            for char, count in Counter(name).items():
                self.by_char[char].append((idx, count))

    def ordered_candidates(self, stale_name: str) -> list[tuple[float, int]]:
        """Candidate indices with exact upper bounds, highest bound first."""
        counts = Counter(stale_name)
        total = len(stale_name)
        bounds: dict[int, int] = {}
        for char, count_a in counts.items():
            for idx, count_b in self.by_char.get(char, ()):
                bounds[idx] = bounds.get(idx, 0) + min(count_a, count_b)
        return sorted(
            ((2.0 * bound / (total + self.lengths[idx]), idx) for idx, bound in bounds.items()),
            key=lambda pair: (-pair[0], self.names[pair[1]]),
        )


def _canonical_entry_with_ratio(
    stale_name: str,
    entries: Sequence[ProgrammePlanEntry],
    *,
    candidate_index: _NameCandidateIndex | None = None,
) -> tuple[ProgrammePlanEntry, float]:
    """The most similar current row and its SequenceMatcher ratio (exact).

    For large institutions an upper-bound index prunes candidates whose
    character multiset cannot beat the best ratio found so far, so the number
    of SequenceMatcher calls is bounded by genuine name similarity rather
    than quadratic in the institution's programme count. Results are identical
    to the unpruned minimum by ``(-ratio, normalised_name)``.
    """
    if len(entries) <= 16 or candidate_index is None:
        entry = min(
            entries,
            key=lambda item: (
                -SequenceMatcher(None, stale_name, item.normalised_name).ratio(),
                item.normalised_name,
            ),
        )
        return entry, SequenceMatcher(None, stale_name, entry.normalised_name).ratio()
    best_entry: ProgrammePlanEntry | None = None
    best_ratio = -1.0
    for upper_bound, idx in candidate_index.ordered_candidates(stale_name):
        if best_entry is not None and upper_bound < best_ratio:
            break
        entry = candidate_index.entries[idx]
        ratio = SequenceMatcher(None, stale_name, entry.normalised_name).ratio()
        if best_entry is None or (-ratio, entry.normalised_name) < (
            -best_ratio,
            best_entry.normalised_name,
        ):
            best_entry, best_ratio = entry, ratio
    if best_entry is None:
        best_entry = min(entries, key=lambda item: item.normalised_name)
        best_ratio = 0.0
    return best_entry, best_ratio


def _park_stale_row(
    programmes: Any,
    row: Any,
    reason: str,
    *,
    dry_run: bool,
    extra: Mapping[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Park one stored row that has no fold target: ``needs_review`` + reason.

    The row's scope state is preserved exactly (``in_scope``/tier/reason and
    the evidence behind them): parking is a review gate, not a scope
    decision, and ``needs_review`` already excludes the row from scoring.
    The row is never folded and never deleted. Returns ``(parked, audit)``;
    a dry run reports the planned park and writes nothing.
    """
    row_id = int(row.id)
    existing_reasons = [str(item) for item in (getattr(row, "review_reasons", None) or [])]
    entry: dict[str, Any] = {
        "institution_id": int(row.institution_id),
        "reason": reason,
        "programme_id": row_id,
        "name": getattr(row, "name", None),
        "normalised_name": getattr(row, "normalised_name", None),
    }
    if extra:
        entry.update(extra)
    if dry_run:
        entry["park"] = "planned"
        return 1, entry
    updater = getattr(programmes, "update_scope", None)
    if not callable(updater):
        entry["park"] = "unsupported_by_repo"
        return 0, entry
    updater(
        row_id,
        in_scope=bool(getattr(row, "in_scope", True)),
        scope_reason=getattr(row, "scope_reason", None),
        scope_tier=getattr(row, "scope_tier", None),
        scope_evidence=list(getattr(row, "scope_evidence", None) or []),
        scope_model=getattr(row, "scope_model", None),
        scope_prompt_version=getattr(row, "scope_prompt_version", None),
        scope_cached=bool(getattr(row, "scope_cached", False)),
        needs_review=True,
        review_reasons=list(dict.fromkeys([*existing_reasons, reason])),
        scope_decided_at=getattr(row, "scope_decided_at", None),
    )
    entry["park"] = "parked"
    return 1, entry


def _reconcile_stale_rows(
    programmes: Any,
    entries: Sequence[ProgrammePlanEntry],
    record_ids: Mapping[tuple[int, str], int],
    *,
    lookup_available: bool,
    dry_run: bool,
    skip_ids: set[int] | None = None,
    mapping: ProgrammeMapping | None = None,
) -> tuple[int, list[dict[str, Any]], int]:
    """Fold stored rows the plan no longer produces into their current row.

    A programmes row is a materialised view of claims. When a name is renamed,
    re-aliased or re-normalised, the old key's row stays behind and blocks
    scoring as ``needs_review`` forever while a second row for the same
    programme is current. Per institution, every stored key outside the plan's
    current set is merged into the most similar current entry: ``merge_into``
    moves cost items and inherits field sources, claims are untouched, and the
    audit entry records what happened. A current row is never a source, and a
    second pass finds nothing (the stale keys are gone).

    ALL stored institutions are reconciled, not only those present in this
    run's plan: an institution whose claims produced no draft this run (every
    claim superseded, say) still holds stored rows whose ``field_sources``
    point at dead claims, and leaving them untouched left a scoreable orphan
    behind. Such a row has no fold target, so it is parked ``needs_review``
    with ``stale_no_current_entry`` — kept for audit, never deleted, gated
    from scoring by the review flag — and a second pass parks nothing more.
    Repos without ``list_all`` fall back to the plan's institutions (the
    legacy fake shape); the real repo enumerates every stored row.

    A fold is only made when the most similar current row clears the
    registry ratio floor (``stale_fold_min_ratio``, 0.75 — genuine stale
    folds score >= 0.824, the observed wrong folds <= 0.727). Below the
    floor the stale row is parked with ``stale_below_fold_threshold``,
    exactly like a no-target orphan, never folded into an unrelated row.
    """
    if not lookup_available:
        return 0, [], 0
    fold_floor = (
        float(mapping.stale_fold_min_ratio)
        if mapping is not None
        else ProgrammeMapping.from_params(None).stale_fold_min_ratio
    )
    lister = getattr(programmes, "list_for_institution", None)
    list_all = getattr(programmes, "list_all", None)
    if not callable(lister) and not callable(list_all):
        return 0, [], 0
    merge_into = getattr(programmes, "merge_into", None)
    current: dict[int, list[ProgrammePlanEntry]] = {}
    for entry in entries:
        current.setdefault(entry.institution_id, []).append(entry)
    stored_by_institution: dict[int, list[Any]] = {}
    if callable(list_all):
        for row in list_all() or []:
            stored_by_institution.setdefault(int(row.institution_id), []).append(row)
    elif callable(lister):
        for institution_id in sorted(current):
            stored_by_institution[institution_id] = list(lister(institution_id) or [])
    merged = 0
    parked = 0
    audit: list[dict[str, Any]] = []
    indexes: dict[int, _NameCandidateIndex] = {}
    for institution_id in sorted(set(current) | set(stored_by_institution)):
        peers = current.get(institution_id, [])
        current_keys = {entry.normalised_name for entry in peers}
        for row in stored_by_institution.get(institution_id, []):
            row_id = int(row.id)
            if skip_ids and row_id in skip_ids:
                continue
            stale_name = str(getattr(row, "normalised_name", "") or "")
            if stale_name in current_keys:
                continue
            if not peers:
                existing_reasons = [
                    str(item) for item in (getattr(row, "review_reasons", None) or [])
                ]
                if STALE_NO_CURRENT_ENTRY in existing_reasons and getattr(
                    row, "needs_review", False
                ):
                    continue
                count, entry = _park_stale_row(
                    programmes, row, STALE_NO_CURRENT_ENTRY, dry_run=dry_run
                )
                parked += count
                audit.append(entry)
                continue
            if institution_id not in indexes and len(peers) > 16:
                indexes[institution_id] = _NameCandidateIndex(peers)
            survivor, fold_ratio = _canonical_entry_with_ratio(
                stale_name, peers, candidate_index=indexes.get(institution_id)
            )
            if fold_ratio < fold_floor:
                existing_reasons = [
                    str(item) for item in (getattr(row, "review_reasons", None) or [])
                ]
                if STALE_BELOW_FOLD_THRESHOLD in existing_reasons and getattr(
                    row, "needs_review", False
                ):
                    continue
                count, park_entry = _park_stale_row(
                    programmes,
                    row,
                    STALE_BELOW_FOLD_THRESHOLD,
                    dry_run=dry_run,
                    extra={
                        "fold_ratio": round(fold_ratio, 4),
                        "fold_threshold": fold_floor,
                        "candidate_merged_into": survivor.name,
                        "candidate_merged_into_normalised_name": survivor.normalised_name,
                    },
                )
                parked += count
                audit.append(park_entry)
                continue
            target_id = record_ids.get((institution_id, survivor.normalised_name))
            entry = {
                "institution_id": institution_id,
                "reason": STALE_PROGRAMME_MERGED,
                "programme_id": row_id,
                "name": row.name,
                "normalised_name": stale_name,
                "merged_into_id": target_id,
                "merged_into": survivor.name,
                "merged_into_normalised_name": survivor.normalised_name,
                "fold_ratio": round(fold_ratio, 4),
                "fold_threshold": fold_floor,
            }
            if dry_run:
                entry["merge"] = "planned"
                merged += 1
            elif not callable(merge_into):
                entry["merge"] = "unsupported_by_repo"
            elif target_id is None:
                entry["merge"] = "no_target_row"
            elif target_id == row_id:
                entry["merge"] = "nothing_to_fold"
            else:
                entry["merged_rows"] = merge_into(
                    row_id,
                    target_id,
                    inheritable_predicates=merge_inheritable_predicates(
                        mapping or ProgrammeMapping.from_params(None)
                    ),
                )
                entry["merge"] = "folded"
                merged += 1
            audit.append(entry)
    return merged, audit, parked


def materialise_from_database(
    database: Any,
    registry: Any | None = None,
    *,
    scoper: Any | None = None,
    router: Any | None = None,
    server_phase: Any | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> MaterialiseResult:
    """One-shot materialisation against a database, without crawling.

    The mapping comes from the registry's institution-site source
    (``params.programme_mapping``) when a registry is supplied, otherwise from
    the committed defaults — the same resolution the crawl-path stage uses.
    When no ``scoper`` is supplied one is built from the registry's
    ``config/programmes.yaml`` taxonomy (Tier 1 + cached manual decisions);
    ``router`` (the provider-agnostic model router) additionally enables the
    Tier-2 semantic classifier. Without a router, names no rule decides stay
    ``uncertain`` → ``needs_review`` — conservative by construction.
    ``server_phase`` owns the local text model around the classifier's calls.
    """
    from fmd.orchestrate.ingest import ProgrammeStage

    stage = ProgrammeStage.from_database(database, registry)
    mapping = stage.mapping()
    if scoper is None:
        scoper = _scoper_for(database, registry, mapping, router=router, server_phase=server_phase)
    gapfill_requests, gapfill_cooldowns, gapfill_max_attempts = (
        (None, None, 1) if dry_run else _seats_gapfill_sink(database)
    )
    return materialise_programmes(
        stage.programmes,
        stage.entities,
        mapping,
        scoper=scoper,
        dry_run=dry_run,
        force=force,
        gapfill_requests=gapfill_requests,
        gapfill_cooldowns=gapfill_cooldowns,
        gapfill_max_attempts=gapfill_max_attempts,
    )


def _scoper_for(
    database: Any,
    registry: Any | None,
    mapping: ProgrammeMapping,
    *,
    router: Any | None,
    server_phase: Any | None = None,
) -> Any | None:
    """A scoper over the registry taxonomy, or ``None`` without one.

    The decision store is the DB repo when available (the cache and the
    manual-decision learning loop persist); test fakes without the scope
    methods simply run store-less.
    """
    programmes_config = getattr(registry, "programmes", None)
    if programmes_config is None:
        return None
    from fmd.programmes.service import RepoDecisionStore, build_scoper

    store = None
    if callable(getattr(database, "connection", None)):
        from fmd.db.repositories import ProgrammesRepo

        store = RepoDecisionStore(ProgrammesRepo(database))
    return build_scoper(registry, mapping, store=store, router=router, server_phase=server_phase)


def materialise_stage_run(stage: Any, *, summary: RunSummary) -> list[Any]:
    """Drive the crawl-path stage through the same implementation.

    ``force=True`` keeps the stage's historical semantics (every draft is
    rewritten on every run, so a vanished claim cannot linger); the on-demand
    CLI defaults to writing only changed rows. The stage is scoped with the
    registry taxonomy (Tier 1 rules + stored manual decisions, no router —
    names no rule decides stay ``uncertain`` → ``needs_review`` and are queued
    for `fmd programmes requalify`, which runs the full semantic pass).
    """
    mapping = stage.mapping()
    scoper = None
    programmes_config = getattr(stage, "registry", None)
    if programmes_config is not None and getattr(programmes_config, "programmes", None):
        from fmd.programmes.service import RepoDecisionStore, build_scoper

        store = None
        if hasattr(stage.programmes, "scope_decision_get"):
            store = RepoDecisionStore(stage.programmes)
        scoper = build_scoper(stage.registry, mapping, store=store, router=None)
    gapfill_requests, gapfill_cooldowns, gapfill_max_attempts = _seats_gapfill_sink(
        getattr(stage, "database", None)
    )
    result = materialise_programmes(
        stage.programmes,
        stage.entities,
        mapping,
        scoper=scoper,
        dry_run=False,
        force=True,
        gapfill_requests=gapfill_requests,
        gapfill_cooldowns=gapfill_cooldowns,
        gapfill_max_attempts=gapfill_max_attempts,
    )
    summary.bump("programme_claims", result.claims)
    summary.bump("programmes_without_seats", result.programmes_without_seats)
    summary.bump("seats_gapfill_queued", result.seats_gapfill_queued)
    summary.bump("seats_gapfill_skipped", result.seats_gapfill_skipped)
    summary.bump("programmes_without_medium", result.programmes_without_medium)
    summary.bump("medium_gapfill_queued", result.medium_gapfill_queued)
    summary.bump("medium_gapfill_skipped", result.medium_gapfill_skipped)
    summary.bump("programmes_without_affiliation", result.programmes_without_affiliation)
    summary.bump("affiliation_gapfill_queued", result.affiliation_gapfill_queued)
    summary.bump("affiliation_gapfill_skipped", result.affiliation_gapfill_skipped)
    summary.bump("programmes_rejected", len(result.rejected))
    if result.rejected:
        summary.metadata["programme_rejections"] = list(result.rejected)[:50]
    for entry in result.entries:
        if entry.written:
            summary.bump("programmes_created" if entry.action == "create" else "programmes_updated")
            if entry.needs_review:
                summary.bump("programmes_needs_review")
    summary.bump("programmes", result.written)
    summary.bump("programmes_merged", result.merged)
    summary.bump("programmes_retired", result.retired)
    summary.bump("programmes_parked", result.parked)
    summary.metadata["programme_merges"] = (
        [entry for entry in result.rejected if entry.get("reason") == DUPLICATE_PROGRAMME_MERGED]
        + [
            entry
            for entry in result.reconciliations
            if entry.get("reason") != DOCUMENT_TITLE_REFUSED
        ]
    )[:50]
    summary.metadata["programme_retirements"] = [
        entry for entry in result.reconciliations if entry.get("reason") == DOCUMENT_TITLE_REFUSED
    ][:50]
    summary.metadata["programme_aggregates_refused"] = [
        refusal.as_dict() for refusal in result.aggregates_refused
    ][:50]
    counter = getattr(stage.programmes, "counts", None)
    if counter is not None:
        with contextlib.suppress(Exception):  # observability only
            summary.metadata["programmes"] = dict(counter())
    return [entry.record for entry in result.entries if entry.written]


__all__ = [
    "AFFILIATION_THIN_REASON",
    "MEDIUM_THIN_REASON",
    "AggregateRefusal",
    "EvidenceCompleteness",
    "FieldChange",
    "MaterialiseResult",
    "ProgrammePlanEntry",
    "SEATS_GAP_FIELD",
    "SEATS_GAP_PREDICATE",
    "STALE_BELOW_FOLD_THRESHOLD",
    "STALE_NO_CURRENT_ENTRY",
    "STALE_PROGRAMME_MERGED",
    "component_index",
    "evidence_completeness",
    "materialise_from_database",
    "materialise_programmes",
    "materialise_stage_run",
    "programme_create_from_draft",
]
