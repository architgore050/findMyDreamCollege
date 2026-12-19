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
  untouched, its field sources the survivor lacks are inherited, and the fold
  is recorded in the result's audit list. Two current rows are never merged,
  and a second pass merges nothing.

Nothing here reads the network or a model. ``dry_run=True`` builds and reports
the whole plan and writes nothing.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from difflib import SequenceMatcher
from typing import Any

from fmd.db.repositories import ProgrammeCreate
from fmd.ingest.programmes import (
    AGGREGATE_SEATS_REFUSED,
    ATTRIBUTE_FIELDS,
    DUPLICATE_PROGRAMME_MERGED,
    ProgrammeDraft,
    ProgrammeMapping,
    field_for_predicate_map,
    names_are_similar,
    programme_drafts,
    synonym_identity,
)
from fmd.orchestrate.ledger import RunSummary

#: Reason recorded when a stored row's normalised name is no longer in the
#: plan's current set and it is folded into the most similar current row.
STALE_PROGRAMME_MERGED = "stale_programme_name_merged"

#: Why a stored row was folded: its key was exactly the adjudicated duplicate's
#: key, both keys resolve into one declared synonym group, or an older spelling
#: was close enough to that group's aliases. Recorded on every fold so the
#: audit says what identity evidence justified deleting the row.
BASIS_EXACT_NAME = "exact_normalised_name"
BASIS_SYNONYM_GROUP = "synonym_group"
BASIS_NAME_SIMILARITY = "name_similarity"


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
    #: One audit entry per stored row that was folded (or kept because it had
    #: no current row to fold into): ids, names, merge status and repo stats.
    reconciliations: tuple[dict[str, Any], ...] = ()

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


# ----------------------------------------------------------------- entrypoint


def materialise_programmes(
    programmes: Any,
    entities: Any | None = None,
    mapping: ProgrammeMapping | None = None,
    *,
    scoper: Any | None = None,
    dry_run: bool = False,
    force: bool = False,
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
    fetch = getattr(programmes, "materialisation_claims", None)
    claims: list[Any] = (
        list(fetch(inventory_evidence_predicates=mapping.institution_recognition_predicates) or [])
        if callable(fetch)
        else []
    )
    field_for_predicate = field_for_predicate_map(mapping)

    drafts, rejected = programme_drafts(
        claims,
        mapping,
        resolve_institution=_resolve_institution_fn(entities),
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
    merged = _fold_existing_duplicates(
        programmes,
        rejected,
        record_ids,
        mapping=mapping,
        lookup_available=lookup_available,
        dry_run=dry_run,
        folded_ids=folded_ids,
    )
    stale_merged, reconciliations = _reconcile_stale_rows(
        programmes,
        entries,
        record_ids,
        mapping=mapping,
        lookup_available=lookup_available,
        dry_run=dry_run,
        skip_ids=folded_ids,
    )

    return MaterialiseResult(
        claims=len(claims),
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
        reconciliations=tuple(reconciliations),
    )


def _fold_existing_duplicates(
    programmes: Any,
    rejected: list[dict[str, Any]],
    record_ids: Mapping[tuple[int, str], int],
    *,
    mapping: ProgrammeMapping,
    lookup_available: bool,
    dry_run: bool,
    folded_ids: set[int] | None = None,
) -> int:
    """Merge rows a synonym adjudication folded into a survivor.

    New duplicates can no longer be written (the drafts are already folded),
    but a row materialised before the synonym group existed is still in the
    database and still blocks scoring as ``needs_review``. It is a derived view
    of the same claims, so it is folded into the survivor (``merge_into`` moves
    cost items and deletes the row; claims are untouched) and the audit entry
    records what was deleted and on what identity basis.

    The stored row is resolved by identity, not only by exact key: the
    adjudicator may have decided ``bsc mls`` is ``bsc mlt`` while the row was
    materialised as ``bachelorof medical laboratory science`` (drained13). The
    row's key or name must resolve into the adjudicated synonym group; an
    unrelated row, or one the plan still writes, is never a source. A dry run
    reports the plan only.
    """
    merge_into = getattr(programmes, "merge_into", None)
    lister = getattr(programmes, "list_for_institution", None)
    current_ids = set(record_ids.values())
    merged = 0
    for entry in rejected:
        if entry.get("reason") != DUPLICATE_PROGRAMME_MERGED:
            continue
        institution_id = int(entry["entity_id"])
        kept_id = record_ids.get((institution_id, entry["merged_into_normalised_name"]))
        candidates: list[tuple[Any, str]] = []
        if lookup_available:
            duplicate = _existing_row(programmes, institution_id, entry["normalised_name"])
            if duplicate is not None and int(duplicate.id) not in current_ids:
                candidates.append((duplicate, BASIS_EXACT_NAME))
            if callable(lister):
                seen = {int(row.id) for row, _basis in candidates}
                for row in lister(institution_id):
                    row_id = int(row.id)
                    if row_id in seen or row_id in current_ids:
                        continue
                    if kept_id is not None and row_id == kept_id:
                        continue
                    basis = _duplicate_basis(row, entry, mapping)
                    if basis is not None:
                        candidates.append((row, basis))
        if not candidates:
            entry["merge"] = "nothing_to_fold"
            continue
        if dry_run:
            # The survivor may itself be a planned create: the ids do not exist
            # yet, but the fold is exactly what a real run would do.
            entry["merge"] = "planned"
            entry["folded_rows"] = [
                {
                    "programme_id": int(row.id),
                    "normalised_name": getattr(row, "normalised_name", None),
                    "basis": basis,
                    "merge": "planned",
                }
                for row, basis in candidates
            ]
            merged += len(candidates)
            if folded_ids is not None:
                folded_ids.update(int(row.id) for row, _basis in candidates)
            continue
        if kept_id is None:
            entry["merge"] = "nothing_to_fold"
            continue
        if not callable(merge_into):
            entry["merge"] = "unsupported_by_repo"
            continue
        folded_rows: list[dict[str, Any]] = []
        totals = {"cost_items_moved": 0, "field_sources_inherited": 0, "rows_deleted": 0}
        for row, basis in candidates:
            if int(row.id) == kept_id:
                continue
            stats = merge_into(int(row.id), kept_id)
            folded_rows.append(
                {
                    "programme_id": int(row.id),
                    "normalised_name": getattr(row, "normalised_name", None),
                    "basis": basis,
                    "merged_rows": stats,
                }
            )
            for key in totals:
                totals[key] += int(stats.get(key, 0))
            if folded_ids is not None:
                folded_ids.add(int(row.id))
        if not folded_rows:
            entry["merge"] = "nothing_to_fold"
            continue
        entry["merge"] = "folded"
        entry["merged_rows"] = totals
        entry["folded_rows"] = folded_rows
        merged += len(folded_rows)
    return merged


def _duplicate_basis(row: Any, entry: Mapping[str, Any], mapping: ProgrammeMapping) -> str | None:
    """Why a stored row is the adjudicated duplicate, or ``None``.

    The row's current key is tried first, then the printed name (an older row
    may carry a key from a previous normalisation while its name still resolves
    through the alias table). Only membership of the entry's declared synonym
    group counts - the same identity the adjudicator used.
    """
    group = entry.get("synonym_group")
    if not group:
        return None
    for value in (getattr(row, "normalised_name", None), getattr(row, "name", None)):
        if not value:
            continue
        identity = synonym_identity(str(value), mapping)
        if identity is None or identity[0] != group:
            continue
        return BASIS_SYNONYM_GROUP if identity[1] == "declared_member" else BASIS_NAME_SIMILARITY
    return None


def _identity_basis(left: str, right: str, mapping: ProgrammeMapping) -> str | None:
    """The identity evidence that two keys are one programme, or ``None``."""
    if left == right:
        return BASIS_EXACT_NAME
    left_identity = synonym_identity(left, mapping)
    right_identity = synonym_identity(right, mapping)
    if (
        left_identity is not None
        and right_identity is not None
        and left_identity[0] == right_identity[0]
    ):
        if "declared_member" in (left_identity[1], right_identity[1]):
            return BASIS_SYNONYM_GROUP
        return BASIS_NAME_SIMILARITY
    if names_are_similar(left, right, mapping):
        return BASIS_NAME_SIMILARITY
    return None


def _canonical_entry(
    stale_name: str, entries: Sequence[ProgrammePlanEntry], mapping: ProgrammeMapping
) -> tuple[ProgrammePlanEntry, str] | None:
    """The current row a stale key most likely renamed into, and why.

    Identity is the guard, not raw spelling similarity: a row is only a
    candidate when the two keys name the same programme (one synonym group, or
    a conservative name match). Pure similarity folded a bachelor's MLT row
    into a master's MLS row in drained13. Deterministic: highest ratio, then
    key. ``None`` means the stale row has no identity match and is left alone.
    """
    candidates: list[tuple[float, str, ProgrammePlanEntry, str]] = []
    for entry in entries:
        basis = _identity_basis(stale_name, entry.normalised_name, mapping)
        if basis is None:
            continue
        ratio = SequenceMatcher(None, stale_name, entry.normalised_name).ratio()
        candidates.append((ratio, entry.normalised_name, entry, basis))
    if not candidates:
        return None
    _ratio, _key, entry, basis = min(candidates, key=lambda item: (-item[0], item[1]))
    return entry, basis


def _reconcile_stale_rows(
    programmes: Any,
    entries: Sequence[ProgrammePlanEntry],
    record_ids: Mapping[tuple[int, str], int],
    *,
    mapping: ProgrammeMapping,
    lookup_available: bool,
    dry_run: bool,
    skip_ids: set[int] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Fold stored rows the plan no longer produces into their current row.

    A programmes row is a materialised view of claims. When a name is renamed,
    re-aliased or re-normalised, the old key's row stays behind and blocks
    scoring as ``needs_review`` forever while a second row for the same
    programme is current. Per institution, every stored key outside the plan's
    current set is matched by identity to a current entry and merged into it:
    ``merge_into`` moves cost items and inherits field sources, claims are
    untouched, and the audit entry records what happened and why. A current
    row is never a source, an unrelated row is never folded, and a second pass
    finds nothing (the stale keys are gone).
    """
    if not lookup_available or not entries:
        return 0, []
    lister = getattr(programmes, "list_for_institution", None)
    if not callable(lister):
        return 0, []
    merge_into = getattr(programmes, "merge_into", None)
    current: dict[int, list[ProgrammePlanEntry]] = {}
    for entry in entries:
        current.setdefault(entry.institution_id, []).append(entry)
    merged = 0
    audit: list[dict[str, Any]] = []
    for institution_id in sorted(current):
        peers = current[institution_id]
        current_keys = {entry.normalised_name for entry in peers}
        for row in lister(institution_id):
            row_id = int(row.id)
            if skip_ids and row_id in skip_ids:
                continue
            stale_name = str(getattr(row, "normalised_name", "") or "")
            if stale_name in current_keys:
                continue
            match = _canonical_entry(stale_name, peers, mapping)
            if match is None:
                audit.append(
                    {
                        "institution_id": institution_id,
                        "reason": STALE_PROGRAMME_MERGED,
                        "programme_id": row_id,
                        "name": row.name,
                        "normalised_name": stale_name,
                        "merge": "no_identity_match",
                    }
                )
                continue
            survivor, basis = match
            target_id = record_ids.get((institution_id, survivor.normalised_name))
            entry: dict[str, Any] = {
                "institution_id": institution_id,
                "reason": STALE_PROGRAMME_MERGED,
                "programme_id": row_id,
                "name": row.name,
                "normalised_name": stale_name,
                "merged_into_id": target_id,
                "merged_into": survivor.name,
                "merged_into_normalised_name": survivor.normalised_name,
                "basis": basis,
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
                entry["merged_rows"] = merge_into(row_id, target_id)
                entry["merge"] = "folded"
                merged += 1
            audit.append(entry)
    return merged, audit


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
    return materialise_programmes(
        stage.programmes,
        stage.entities,
        mapping,
        scoper=scoper,
        dry_run=dry_run,
        force=force,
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
    result = materialise_programmes(
        stage.programmes,
        stage.entities,
        mapping,
        scoper=scoper,
        dry_run=False,
        force=True,
    )
    summary.bump("programme_claims", result.claims)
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
    summary.metadata["programme_merges"] = (
        [entry for entry in result.rejected if entry.get("reason") == DUPLICATE_PROGRAMME_MERGED]
        + list(result.reconciliations)
    )[:50]
    summary.metadata["programme_aggregates_refused"] = [
        refusal.as_dict() for refusal in result.aggregates_refused
    ][:50]
    counter = getattr(stage.programmes, "counts", None)
    if counter is not None:
        with contextlib.suppress(Exception):  # observability only
            summary.metadata["programmes"] = dict(counter())
    return [entry.record for entry in result.entries if entry.written]


__all__ = [
    "AggregateRefusal",
    "EvidenceCompleteness",
    "FieldChange",
    "MaterialiseResult",
    "ProgrammePlanEntry",
    "STALE_PROGRAMME_MERGED",
    "component_index",
    "evidence_completeness",
    "materialise_from_database",
    "materialise_programmes",
    "materialise_stage_run",
    "programme_create_from_draft",
]
