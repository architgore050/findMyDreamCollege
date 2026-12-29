"""Materialise exam_windows rows from *supported* exam-notification claims.

The exam window is extracted as claims (``exam.name``, ``exam.cycle_year``,
``exam.registration_opens`` / ``_closes``, ``exam.sitting_dates``) but nothing
projected those claims into ``exam_windows``: the API and the exams page read
that table, so a verified window stayed invisible and every seeded exam kept a
NULL window. This module is the write path, and it is deliberately narrow:

* input is positively verified, unsuperseded, non-modelled claims from
  ``role='evidence'`` documents (the same eligibility rule programme
  materialisation uses) - a rejected or unverified quote never becomes a row;
* claims are grouped by extraction (one exam-notification record per window)
  and identified by the printed ``exam.name`` matched against the exam
  catalogue; when no usable name was printed, the name is recovered from the
  extraction's own surrounding text (its claim quotes, printed values and the
  document URL) - never from another document - and a name still absent is
  *skipped with a reason*, never guessed into an exam id;
* the catalogue is the single authority and stays curated. It names the
  admission exams an applicant can actually need (a university's common
  entrance test, its PG entrance), so an institution-internal exam, a
  recruitment test or another programme's examination never widens it: a
  window on an exam no MLT admission depends on is bad data, not coverage.
  A printed name that is not in the catalogue is therefore a non-admission
  event *by construction* - the catalogue only holds admission exams - and is
  reported as ``exam_not_in_catalogue``. The catalogue check runs before the
  window-field check whenever a name is printed, so a named-but-dateless
  uncatalogued exam reports ``exam_not_in_catalogue``, never
  ``no_window_field``; unnamed extractions keep ``no_exam_name`` /
  ``no_window_field``. The crawler still extracts the
  evidence (claims are append-only), and every refusal to project it is
  counted by reason so a zero is visible;
* every eligible claim is accounted for exactly once: it lands in a
  materialised window's ``claim_ids`` or in one skip record's ``claim_ids``
  (``no_window_field``, ``no_exam_name``, ``no_cycle_year``,
  ``exam_not_in_catalogue``, ``ambiguous_exam_name``, ``empty_exam_name``),
  so ``claims == accounted`` always holds and a skip is never a silent loss;
* a non-Latin printed name is normalised with its own script intact (letters,
  marks and digits are kept), so a Devanagari name is reported as an
  uncatalogued exam with its normalised form, never silently as an empty name;
* the cycle year comes from the ``exam.cycle_year`` claim (qualifier first,
  then the printed value) or from the exam name; no year means no row;
* a month-precision date is never turned into a day: the datetime column stays
  NULL and ``source_claim_id`` points at the claim whose qualifier carries
  ``precision: month`` (the API decides that window from the claim, not the
  column);
* a date-only close is stored at 00:00 IST of the printed day (the printed day
  itself, never an invented time) and ``source_claim_id`` names it: the API
  decides the day boundary from the claim value, so the printed day stays open
  through the day exactly as the filter treats it;
* merging is per ``(exam_id, cycle_year)``: a later extraction fills the fields
  it has, never erases one it does not, and sitting dates accumulate;
* idempotent: an unchanged window is not rewritten.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, timezone
from typing import Any

from fmd.db.repositories import ExamWindowCreate
from fmd.orchestrate.ledger import counter_code

#: Printed deadlines are IST; a date-only value has no time of its own.
_IST = timezone(timedelta(hours=5, minutes=30), "Asia/Kolkata")

EXAM_NAME = "exam.name"
EXAM_CYCLE = "exam.cycle_year"
EXAM_OPENS = "exam.registration_opens"
EXAM_CLOSES = "exam.registration_closes"
EXAM_SITTINGS = "exam.sitting_dates"

#: Every predicate that feeds one exam window row.
WINDOW_PREDICATES: tuple[str, ...] = (
    EXAM_NAME,
    EXAM_CYCLE,
    EXAM_OPENS,
    EXAM_CLOSES,
    EXAM_SITTINGS,
)

#: The claim whose precision/date_text the API cites for a window: the close
#: decides (spec 17), the open is the next best, a sitting date is informational.
_DECIDING_ORDER = (EXAM_CLOSES, EXAM_OPENS, EXAM_SITTINGS)

_YEAR = re.compile(r"\b(19|20)\d{2}\b")
_MONTH_VALUE = re.compile(r"^\d{4}-\d{2}$")


# ------------------------------------------------------------------ exam identity


def _normalise_exam_name(name: str) -> str:
    """Case-fold and strip punctuation, keeping every script's letters.

    NFKC composes the text, then only letters, marks and digits survive
    (``unicodedata.category`` L*/M*/N*). Devanagari vowel signs and viramas are
    marks, so a Hindi exam name normalises to a non-empty string instead of
    collapsing to "" and being misreported as an empty name. Latin names are
    unchanged (punctuation becomes a space, runs collapse).
    """
    text = unicodedata.normalize("NFKC", str(name or "")).casefold()
    kept = "".join(
        character if unicodedata.category(character)[0] in {"L", "M", "N"} else " "
        for character in text
    )
    return re.sub(r"\s+", " ", kept).strip()


def _candidate_names(exam: Any) -> list[str]:
    """Every printed form one catalogue exam answers to: its name and aliases."""
    names = [str(getattr(exam, "name", "") or "")]
    names.extend(str(alias) for alias in getattr(exam, "aliases", None) or ())
    return [name for name in names if name.strip()]


def match_exam(name: str, catalogue: Sequence[Any]) -> tuple[str | None, str]:
    """The catalogue exam a printed name denotes, or ``(None, reason)``.

    Exact normalised equality, or one normalised name being a token prefix of
    the other (``MHT CET (PCB) 2027`` -> ``MHT CET (PCB)``), over the exam's
    name and its aliases. Two catalogue matches is ambiguous and is reported,
    never tie-broken.
    """
    wanted = _normalise_exam_name(name)
    if not wanted:
        return None, "empty_exam_name"
    matches: set[str] = set()
    for exam in catalogue:
        exam_id = getattr(exam, "id", None)
        if not exam_id:
            continue
        for printed in _candidate_names(exam):
            candidate = _normalise_exam_name(printed)
            if not candidate:
                continue
            if (
                wanted == candidate
                or wanted.startswith(candidate + " ")
                or candidate.startswith(wanted + " ")
            ):
                matches.add(str(exam_id))
                break
    if len(matches) == 1:
        return matches.pop(), ""
    if not matches:
        return None, "exam_not_in_catalogue"
    return None, "ambiguous_exam_name"


def _recovery_text(rows: Sequence[Any]) -> str:
    """The extraction's own surrounding text, for a name that was not extracted.

    The claim quotes and printed values are spans of the same document, and the
    document URL is its identity: all three are evidence of what the document
    is about. Another document's text is never consulted.
    """
    parts: list[str] = []
    url = ""
    for row in rows:
        quote = str(_get(row, "quote") or "").strip()
        if quote:
            parts.append(quote)
        value = _get(row, "value")
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
        url = url or str(_get(row, "document_url") or "")
    if url:
        parts.append(url)
    return "\n".join(parts)


def match_exam_in_text(text: str, catalogue: Sequence[Any]) -> tuple[str | None, str]:
    """The catalogue exam named somewhere in free text, or ``(None, reason)``.

    Only used to recover a missing ``exam.name`` from the extraction's own
    text, so a candidate must occur as a whole token sequence (``KCET`` never
    matches inside ``MKCET``). When several exams are named, the most specific
    one wins only if it is unique: ``RUHS CUET-UG`` is the RUHS exam, not also
    the national CUET-UG, while two equally specific names stay ambiguous.
    """
    normalised = _normalise_exam_name(text)
    if not normalised:
        return None, "no_exam_name"
    padded = f" {normalised} "
    hits: dict[str, set[str]] = {}
    for exam in catalogue:
        exam_id = getattr(exam, "id", None)
        if not exam_id:
            continue
        for printed in _candidate_names(exam):
            candidate = _normalise_exam_name(printed)
            if candidate and f" {candidate} " in padded:
                hits.setdefault(str(exam_id), set()).add(candidate)
    if not hits:
        return None, "no_exam_name"
    every_key = {key for keys in hits.values() for key in keys}
    specific = {
        exam_id: {
            key
            for key in keys
            if not any(key != other and f" {key} " in f" {other} " for other in every_key)
        }
        for exam_id, keys in hits.items()
    }
    winners = [exam_id for exam_id, keys in specific.items() if keys]
    if len(winners) == 1:
        return winners[0], ""
    return None, "ambiguous_exam_name"


def _year_of(*values: Any) -> int | None:
    for value in values:
        match = _YEAR.search(str(value or ""))
        if match is not None:
            return int(match.group(0))
    return None


# ------------------------------------------------------------------ value parsing


def _parse_instant(value: Any) -> datetime | None:
    """A day-precision instant from a claim value; ``None`` for a month.

    A date-only value carries no time of its own: it is 00:00 IST of the
    printed day. A month value (``YYYY-MM``) is not a day and stays None. An
    aware ISO datetime is kept as printed (the validator stores UTC).
    """
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=_IST)
    if isinstance(value, date):
        return datetime.combine(value, time(0, 0), tzinfo=_IST)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or _MONTH_VALUE.match(text):
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=_IST)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=_IST)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _observed(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return datetime.min.replace(tzinfo=UTC)


# ------------------------------------------------------------------ plan + write


@dataclass(frozen=True)
class ExamWindowPlanEntry:
    """One planned ``(exam, cycle)`` window and what was written."""

    exam_id: str
    cycle_year: int
    registration_opens: datetime | None
    registration_closes: datetime | None
    sitting_dates: tuple[str, ...]
    source_claim_id: int | None
    claim_ids: tuple[int, ...]
    observed_at: datetime | None
    action: str  # create | update | unchanged
    written: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "exam_id": self.exam_id,
            "cycle_year": self.cycle_year,
            "registration_opens": (
                self.registration_opens.isoformat() if self.registration_opens else None
            ),
            "registration_closes": (
                self.registration_closes.isoformat() if self.registration_closes else None
            ),
            "sitting_dates": list(self.sitting_dates),
            "source_claim_id": self.source_claim_id,
            "claim_ids": list(self.claim_ids),
            "observed_at": self.observed_at.isoformat() if self.observed_at else None,
            "action": self.action,
            "written": self.written,
        }


@dataclass(frozen=True)
class ExamWindowResult:
    """The full exam-window plan (and, without a dry run, the written outcome)."""

    claims: int
    entries: tuple[ExamWindowPlanEntry, ...]
    written: int
    skipped: tuple[dict[str, Any], ...] = ()
    dry_run: bool = False

    @property
    def created(self) -> int:
        return sum(1 for entry in self.entries if entry.action == "create")

    @property
    def updated(self) -> int:
        return sum(1 for entry in self.entries if entry.action == "update")

    @property
    def unchanged(self) -> int:
        return sum(1 for entry in self.entries if entry.action == "unchanged")

    @property
    def accounted(self) -> int:
        """Eligible claims that landed in a window or in a skip record.

        Always equal to ``claims``: a claim that is neither materialised nor
        skipped would be a silent loss, which the planner does not allow.
        """
        return sum(len(entry.claim_ids) for entry in self.entries) + sum(
            len(item.get("claim_ids") or ()) for item in self.skipped
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "claims": self.claims,
            "accounted": self.accounted,
            "entries": [entry.as_dict() for entry in self.entries],
            "written": self.written,
            "created": self.created,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "skipped": list(self.skipped),
            "dry_run": self.dry_run,
        }


def skip_counts(skipped: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Skipped exam windows by reason, sorted: the stage-count keys.

    ``exam_window_skipped.<reason>`` is bumped from this so a zero window count
    is explained on the same summary line that reports it, not buried in
    metadata. Reasons pass through :func:`counter_code`: the planner's codes
    pass unchanged, and any legacy free-text reason lands in its code bucket
    instead of embedding prose in the stage counts.
    """
    counts: dict[str, int] = {}
    for item in skipped:
        reason = counter_code(str(item.get("reason") or "unknown"))
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


@dataclass
class _Draft:
    """A window accumulated from every claim of one extraction."""

    exam_id: str
    cycle_year: int
    opens: datetime | None = None
    closes: datetime | None = None
    sittings: list[str] = field(default_factory=list)
    claim_ids: list[int] = field(default_factory=list)
    deciding: dict[str, tuple[datetime, int]] = field(default_factory=dict)
    observed_at: datetime | None = None

    def add(self, claim: Any) -> None:
        claim_id = int(_get(claim, "id"))
        predicate = str(_get(claim, "predicate"))
        observed = _observed(_get(claim, "observed_at"))
        self.claim_ids.append(claim_id)
        if self.observed_at is None or observed > self.observed_at:
            self.observed_at = observed
        if predicate == EXAM_SITTINGS:
            # Derivation v13 claims carry the parsed ISO date list; claims
            # derived before it carry the printed prose. Both shapes are
            # append-only history, so both read here — a list extends, a
            # legacy string appends verbatim.
            value = _get(claim, "value")
            if isinstance(value, (list, tuple)):
                for item in value:
                    text = str(item or "").strip()
                    if text and text not in self.sittings:
                        self.sittings.append(text)
            else:
                text = str(value or "").strip()
                if text and text not in self.sittings:
                    self.sittings.append(text)
            return
        if predicate not in (EXAM_OPENS, EXAM_CLOSES):
            return
        # The newest claim for one field wins: an older extraction can never
        # overwrite a newer printed window (a month-precision claim is still
        # the newest and leaves the day column NULL, with the source recorded).
        previous = self.deciding.get(predicate)
        if previous is not None and (observed, claim_id) < previous:
            return
        self.deciding[predicate] = (observed, claim_id)
        parsed = _parse_instant(_get(claim, "value"))
        if predicate == EXAM_OPENS:
            self.opens = parsed
        else:
            self.closes = parsed

    def source_claim_id(self) -> int | None:
        for predicate in _DECIDING_ORDER:
            found = self.deciding.get(predicate)
            if found is not None:
                return found[1]
        return self.claim_ids[0] if self.claim_ids else None


def _eligible(claim: Any) -> bool:
    """A claim that may publish a window: verified, live, not modelled.

    The repo query already carries this filter; repeating it here keeps the
    pure planner honest for any caller (a fake, a replay, a future stage).
    """
    return (
        str(_get(claim, "verification_status", "supported")) == "supported"
        and _get(claim, "superseded_by") is None
        and str(_get(claim, "method", "")) != "modelled"
    )


def plan_exam_windows(
    claims: Sequence[Any], catalogue: Sequence[Any]
) -> tuple[list[_Draft], list[dict[str, Any]]]:
    """Accumulate claims into ``(exam, cycle)`` drafts, reporting every skip."""
    by_extraction: dict[int, list[Any]] = defaultdict(list)
    for claim in claims:
        if not _eligible(claim):
            continue
        by_extraction[int(_get(claim, "extraction_id"))].append(claim)

    def skip_record(
        extraction_id: int,
        name: str | None,
        reason: str,
        claim_ids: Sequence[int],
        document_url: str | None,
    ) -> dict[str, Any]:
        """What the planner saw for a refused extraction, including the match key.

        ``normalised_exam_name`` records the text the catalogue was matched
        against: a non-Latin name keeps its script, so a Hindi name is visible
        as an uncatalogued exam rather than disappearing as an "empty" one.
        ``claim_ids`` is what the skip accounts for: every eligible claim of the
        extraction, so ``claims == accounted`` can be checked exactly.
        """
        normalised = _normalise_exam_name(name) if name else ""
        return {
            "extraction_id": extraction_id,
            "reason": reason,
            "exam_name": name,
            "normalised_exam_name": normalised or None,
            "claim_ids": sorted(claim_ids),
            "document_url": document_url,
        }

    drafts: dict[tuple[str, int], _Draft] = {}
    skipped: list[dict[str, Any]] = []
    for extraction_id in sorted(by_extraction):
        rows = by_extraction[extraction_id]
        claim_ids = sorted(int(_get(row, "id")) for row in rows)
        document_url = next(
            (str(_get(row, "document_url")) for row in rows if _get(row, "document_url")),
            None,
        )
        by_predicate: dict[str, list[Any]] = defaultdict(list)
        for row in rows:
            by_predicate[str(_get(row, "predicate"))].append(row)
        names = [str(_get(row, "value") or "") for row in by_predicate.get(EXAM_NAME, [])]
        has_window = any(
            by_predicate.get(predicate) for predicate in (EXAM_OPENS, EXAM_CLOSES, EXAM_SITTINGS)
        )
        printed_name = next((name for name in names if name.strip()), None)
        exam_id: str | None = None
        reason = "no_exam_name"
        if printed_name is not None and _normalise_exam_name(printed_name):
            # Catalogue check BEFORE the window check when a name is printed:
            # a named-but-dateless uncatalogued exam reports
            # exam_not_in_catalogue (or ambiguous_exam_name), never masked
            # behind no_window_field. A catalogued name with no date still
            # reports no_window_field below.
            for name in names:
                if not _normalise_exam_name(name):
                    continue
                exam_id, reason = match_exam(name, catalogue)
                if exam_id is not None:
                    break
            if exam_id is None:
                skipped.append(
                    skip_record(extraction_id, printed_name, reason, claim_ids, document_url)
                )
                continue
        if not has_window:
            # A name or cycle with no date is not a window; it is still accounted.
            # Unnamed extractions keep this reason (no name to catalogue-check).
            skipped.append(
                skip_record(
                    extraction_id,
                    printed_name,
                    "no_window_field",
                    claim_ids,
                    document_url,
                )
            )
            continue
        if exam_id is None and not any(_normalise_exam_name(name) for name in names):
            # No usable name was printed: recover it from this extraction's own
            # surrounding text (quotes, printed values, document URL). A name
            # the extractor did print is never second-guessed.
            recovered, recovery_reason = match_exam_in_text(_recovery_text(rows), catalogue)
            if recovered is not None:
                exam_id = recovered
                names = [*names, recovered]
            elif recovery_reason == "ambiguous_exam_name":
                reason = recovery_reason
        if exam_id is None:
            skipped.append(
                skip_record(
                    extraction_id,
                    next((name for name in names if name.strip()), None),
                    reason,
                    claim_ids,
                    document_url,
                )
            )
            continue
        cycle_values = [str(_get(row, "value") or "") for row in by_predicate.get(EXAM_CYCLE, [])]
        for row in by_predicate.get(EXAM_CYCLE, []):
            qualifier = _get(row, "qualifier") or {}
            if isinstance(qualifier, Mapping) and qualifier.get("cycle_year") is not None:
                cycle_values.insert(0, str(qualifier["cycle_year"]))
        cycle = _year_of(*cycle_values, *names)
        if cycle is None:
            skipped.append(
                skip_record(
                    extraction_id,
                    next((name for name in names if name.strip()), None),
                    "no_cycle_year",
                    claim_ids,
                    document_url,
                )
            )
            continue
        draft = drafts.setdefault((exam_id, cycle), _Draft(exam_id=exam_id, cycle_year=cycle))
        for row in rows:
            # Every claim of a materialising extraction is accounted for in the
            # draft, including one that feeds no window column.
            draft.add(row)
    return list(drafts.values()), skipped


def _same_sittings(left: Sequence[str] | None, right: Sequence[str]) -> bool:
    return list(left or []) == list(right)


def materialise_exam_windows(
    exams: Any,
    claims: Sequence[Any],
    catalogue: Sequence[Any],
    *,
    dry_run: bool = False,
) -> ExamWindowResult:
    """Plan drafts against existing rows and write the changed ones.

    ``exams`` needs ``list_windows(exam_id)`` and ``upsert_window`` (the
    :class:`~fmd.db.repositories.ExamRepository` interface; test fakes use the
    same two methods). ``catalogue`` is the exam catalogue (registry or DB rows)
    that names an exam id for a printed name.
    """
    eligible = [claim for claim in claims if _eligible(claim)]
    drafts, skipped = plan_exam_windows(eligible, catalogue)
    existing: dict[tuple[str, int], Any] = {}
    for exam_id in {draft.exam_id for draft in drafts}:
        for row in exams.list_windows(exam_id):
            existing[(str(row.exam_id), int(row.cycle_year))] = row

    entries: list[ExamWindowPlanEntry] = []
    written = 0
    for draft in drafts:
        key = (draft.exam_id, draft.cycle_year)
        previous = existing.get(key)
        opens = draft.opens or getattr(previous, "registration_opens", None)
        closes = draft.closes or getattr(previous, "registration_closes", None)
        sittings = tuple(
            dict.fromkeys([*(getattr(previous, "sitting_dates", None) or []), *draft.sittings])
        )
        source_claim_id = draft.source_claim_id()
        if source_claim_id is None and previous is not None:
            source_claim_id = getattr(previous, "source_claim_id", None)
        observed_at = draft.observed_at or getattr(previous, "observed_at", None)
        if previous is None:
            action = "create"
        elif (
            opens != previous.registration_opens
            or closes != previous.registration_closes
            or not _same_sittings(previous.sitting_dates, sittings)
        ):
            action = "update"
        else:
            action = "unchanged"
        wrote = False
        if action != "unchanged" and not dry_run:
            exams.upsert_window(
                ExamWindowCreate(
                    exam_id=draft.exam_id,
                    cycle_year=draft.cycle_year,
                    registration_opens=opens,
                    registration_closes=closes,
                    sitting_dates=list(sittings) or None,
                    source_claim_id=source_claim_id,
                    observed_at=observed_at,
                )
            )
            wrote = True
            written += 1
        entries.append(
            ExamWindowPlanEntry(
                exam_id=draft.exam_id,
                cycle_year=draft.cycle_year,
                registration_opens=opens,
                registration_closes=closes,
                sitting_dates=sittings,
                source_claim_id=source_claim_id,
                claim_ids=tuple(sorted(draft.claim_ids)),
                observed_at=observed_at,
                action=action,
                written=wrote,
            )
        )
    entries.sort(key=lambda entry: (entry.exam_id, entry.cycle_year))
    return ExamWindowResult(
        claims=len(eligible),
        entries=tuple(entries),
        written=written,
        skipped=tuple(skipped),
        dry_run=dry_run,
    )


def materialise_exam_windows_from_database(
    database: Any,
    catalogue: Sequence[Any] | None = None,
    *,
    dry_run: bool = False,
) -> ExamWindowResult:
    """One-shot materialisation against the database's verified claims.

    ``catalogue`` defaults to the seeded ``exams`` rows. The pipeline passes
    the registry catalogue instead: it is the same exams plus the fields only
    the registry carries (aliases), and the registry is what the filters use.
    A window written for an exam that was never seeded fails loudly on the
    ``exam_windows`` foreign key - a misconfiguration, not a silent no-op.
    """
    from fmd.db.repositories import ExamsRepo

    exams = ExamsRepo(database)
    if catalogue is None:
        catalogue = exams.list()
    claims = exams.materialisation_claims(WINDOW_PREDICATES)
    return materialise_exam_windows(exams, claims, catalogue, dry_run=dry_run)


__all__ = [
    "EXAM_CLOSES",
    "EXAM_CYCLE",
    "EXAM_NAME",
    "EXAM_OPENS",
    "EXAM_SITTINGS",
    "WINDOW_PREDICATES",
    "ExamWindowPlanEntry",
    "ExamWindowResult",
    "match_exam",
    "match_exam_in_text",
    "materialise_exam_windows",
    "materialise_exam_windows_from_database",
    "plan_exam_windows",
    "skip_counts",
]
