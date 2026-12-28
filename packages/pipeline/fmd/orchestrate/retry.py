"""Bounded retry policy and ledger helpers for parked pipeline failures.

A failure is not a decision. An acquisition OOM, a page-budget abort or one
failed chunk window are host conditions that may clear on their own, so they are
retried with exponential backoff up to a configured bound instead of being
parked in the human queue forever. The durable ledger is ``retry_state``
(migration 0015); this module owns the policy (``config/pipeline.yaml:retry``)
and the small helpers the acquire, extract and plan stages share.

Semantics kept by every caller:

* a retry row is written on failure, deleted on success;
* the queue skips a subject whose row is not due yet or whose attempts are
  exhausted, so a permanently failing subject stops instead of looping;
* after the last attempt the document is parked ``needs_review`` with the
  stable reason (the honest human queue) — unless a human already decided it
  — and its row is settled ``terminal`` (:func:`settle_at_bound`): a spent row
  that stays non-terminal lies about remaining work to every queue and drain
  probe;
* a terminal answer is settled, never retried: a content verdict
  (:func:`is_terminal_plan_reason`), a parked document and a dead URL
  (:func:`is_terminal_http_status`) keep their recorded decision and leave a
  ``terminal`` ledger row that the retry queue excludes (``--force``, or the
  planning pass re-opening a verdict whose settlement inputs changed, is the
  only way back). Only host conditions that may clear on their own
  (missing text, acquisition failure, budget, OOM, failed chunk window) get
  a backoff row;
* a T3 refusal is terminal, not a host condition: it parks immediately with
  the specific review reason (:func:`review_park_reason`) and is never
  settled as a success (the ledger is left for a human to clear);
* a human review action clears the rows, so a person always gets a fresh
  budget and their decision is never overwritten by the retry machinery.

``UNKNOWN`` stays a value: a missing retry row means "no failure recorded", not
"attempts = 0" and never a silent success.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from fmd.paths import resolve_config_dir

logger = logging.getLogger(__name__)

RETRY_SECTION = "retry"


class RetryConfigError(ValueError):
    """The registry's ``retry`` section is missing or invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff (``config/pipeline.yaml:retry``).

    ``backoff_s`` is the delay after the first failure and doubles per attempt,
    capped at ``max_backoff_s``. ``max_attempts`` is the total number of tries
    before the subject is parked or left to a human. ``family_undetected_max_attempts``
    is the tighter bound for a readable document whose text named no family:
    after that many attempts at the same text digest and planner version the
    document is settled as ``family_undetected_exhausted`` instead of buying
    more backoff slots for bytes that already answered.
    """

    max_attempts: int
    backoff_s: int
    max_backoff_s: int
    family_undetected_max_attempts: int = 2

    @classmethod
    def load(cls, config_dir: str | Path | None = None) -> RetryPolicy:
        """Read the policy from the pipeline registry (never a code default)."""
        path = resolve_config_dir(config_dir) / "pipeline.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        section = raw.get(RETRY_SECTION) if isinstance(raw, Mapping) else None
        if not isinstance(section, Mapping):
            raise RetryConfigError(f"{path}: missing the {RETRY_SECTION!r} section")
        try:
            max_attempts = int(section["max_attempts"])
            backoff_s = int(section["backoff_s"])
            max_backoff_s = int(section["max_backoff_s"])
            family_undetected_max_attempts = int(section.get("family_undetected_max_attempts", 2))
        except (KeyError, TypeError, ValueError) as exc:
            raise RetryConfigError(
                f"{path}: retry needs integer max_attempts, backoff_s and max_backoff_s"
            ) from exc
        if max_attempts < 1:
            raise RetryConfigError(f"{path}: retry.max_attempts must be >= 1")
        if backoff_s < 0 or max_backoff_s < 0:
            raise RetryConfigError(f"{path}: retry backoff values must be >= 0")
        if max_backoff_s < backoff_s:
            raise RetryConfigError(f"{path}: retry.max_backoff_s must be >= retry.backoff_s")
        if family_undetected_max_attempts < 1:
            raise RetryConfigError(f"{path}: retry.family_undetected_max_attempts must be >= 1")
        return cls(
            max_attempts=max_attempts,
            backoff_s=backoff_s,
            max_backoff_s=max_backoff_s,
            family_undetected_max_attempts=family_undetected_max_attempts,
        )


#: HTTP statuses that are a terminal answer about the URL itself (RFC 9110:
#: 404 Not Found, 410 Gone). The resource is gone: no planning or retry can
#: bring it back, so the document is rejected once and never re-planned.
TERMINAL_HTTP_STATUSES = frozenset({404, 410})


def is_terminal_http_status(status: int | None) -> bool:
    """True for 404/410: the URL is dead, so the document is terminal."""
    try:
        return status is not None and int(status) in TERMINAL_HTTP_STATUSES
    except (TypeError, ValueError):
        return False


def record_failure(
    repo: Any,
    *,
    subject_id: int,
    stage: str,
    reason: str | None,
    policy: RetryPolicy,
) -> Any | None:
    """Upsert one failure into the retry ledger; return the row (or ``None``).

    ``None`` only for repositories that do not implement the ledger (minimal
    test fakes); the real ``DocumentsRepo`` / ``SnapshotsRepo`` always do.
    """
    recorder = getattr(repo, "record_retry", None)
    if not callable(recorder):
        return None
    return recorder(
        int(subject_id),
        stage=stage,
        reason=reason,
        max_attempts=policy.max_attempts,
        backoff_s=policy.backoff_s,
        max_backoff_s=policy.max_backoff_s,
    )


def clear_failure(repo: Any, *, subject_id: int, stage: str) -> int:
    """Delete the retry row for one subject+stage after a success."""
    clearer = getattr(repo, "clear_retry", None)
    if not callable(clearer):
        return 0
    return int(clearer(int(subject_id), stage=stage) or 0)


def is_exhausted(record: Any | None) -> bool:
    """Has this retry row used its whole bounded budget?"""
    if record is None:
        return False
    attempts = int(getattr(record, "attempts", 0) or 0)
    maximum = int(getattr(record, "max_attempts", 0) or 0)
    return maximum > 0 and attempts >= maximum


#: The four verdicts :func:`retry_gate` can return.
RETRY_DUE = "due"
RETRY_BACKOFF = "backoff"
RETRY_EXHAUSTED = "exhausted"
RETRY_TERMINAL = "terminal"


def retry_gate(record: Any | None, *, now: datetime | None = None) -> str:
    """One queued subject's retry verdict.

    Returns ``due``, ``backoff``, ``exhausted`` or ``terminal``. A missing row
    is ``due``: no failure was recorded, which is never a silent success.
    ``backoff`` means the scheduled attempt has not elapsed yet; ``exhausted``
    means the bounded budget is spent and the caller must park the subject
    instead of reading it again; ``terminal`` means the subject was settled by
    a content verdict and must not be read again unless the caller explicitly
    forces it (the terminal check comes first: a settled row may carry a spent
    attempt count from before it was settled).
    """
    if record is None:
        return RETRY_DUE
    if bool(getattr(record, "terminal", False)):
        return RETRY_TERMINAL
    if is_exhausted(record):
        return RETRY_EXHAUSTED
    next_retry_at = getattr(record, "next_retry_at", None)
    if next_retry_at is not None and next_retry_at > (now or datetime.now(UTC)):
        return RETRY_BACKOFF
    return RETRY_DUE


#: ``documents.plan_reason`` prefix when a T3 refusal parks a document. The
#: specific review reason follows (never a bare tier), so the human queue says
#: *why* the document is there.
T3_PARK_PREFIX = "t3_needs_review:"


def review_park_reason(reasons: Iterable[str]) -> str:
    """Stable ``plan_reason`` for a T3 refusal: ``t3_needs_review:<reason>``."""
    primary = next((str(reason) for reason in reasons if reason), "tier_escalation")
    return f"{T3_PARK_PREFIX}{primary}"


#: Content verdicts that are a final answer about the document, not a host
#: condition. Re-reading the same bytes cannot change them, so they settle the
#: document instead of buying another backoff slot. Everything else in the
#: ledger (missing text, acquisition failure, budget, OOM, failed chunk
#: window) is an attempt that may still succeed.
TERMINAL_PLAN_REASONS = frozenset(
    {
        "not_mlt_relevant",
        "no_mlt_programme",
        "no_plausible_family",
        "ambiguous_family",
        # The cover named a shape no family can classify: re-reading the same
        # bytes cannot turn hostel rules into programme evidence.
        "not_programme_evidence",
        # A readable document whose text named no family kept being re-read at
        # the same text digest and planner version: its bounded budget is spent
        # and the answer is recorded, not retried.
        "family_undetected_exhausted",
    }
)

#: A readable document whose text named no family. Distinct from
#: ``family_undetected_no_text`` (nothing readable) and from
#: ``not_programme_evidence`` (the cover named an administrative shape).
FAMILY_UNDETECTED_TEXT = "family_undetected_text"

#: Terminal verdict for :data:`FAMILY_UNDETECTED_TEXT` once its bounded
#: attempts at the same text digest and planner version are spent.
FAMILY_UNDETECTED_EXHAUSTED = "family_undetected_exhausted"

#: Admission refusal codes: the post-acquisition gates' terminal answer about a
#: document's text (:class:`fmd.plan.gates.AdmissionPolicy`). They are content
#: verdicts: re-reading the same bytes cannot change them, and learning which
#: institution the URL belongs to does not either. Mirrors the extract queue's
#: exclusion list in :mod:`fmd.db.repositories`.
ADMISSION_REFUSAL_REASONS = ("not_mlt_relevant", "no_mlt_programme")

#: Separator carrying the no-new-information fingerprint on a retry reason:
#: ``family_undetected_text|fp:<text digest>:plan_v<version>``. The ledger's
#: ``last_reason`` is the one free-text column (migration 0015), so the
#: fingerprint lives there; :func:`reason_code` recovers the stable code.
FINGERPRINT_SEPARATOR = "|fp:"


def attempt_fingerprint(text_digest: str | None, planner_version: str) -> str:
    """Identity of one planning input: the text read and the planner version.

    Same fingerprint on two attempts means the planner was handed the same
    bytes at the same version, so another read cannot produce new information.
    """
    digest = (text_digest or "no-text")[:12]
    return f"{digest}:plan_v{planner_version}"


def reason_with_fingerprint(reason: str, *, text_digest: str | None, planner_version: str) -> str:
    """Attach the input fingerprint to a retry reason (see :data:`FINGERPRINT_SEPARATOR`)."""
    return f"{reason}{FINGERPRINT_SEPARATOR}{attempt_fingerprint(text_digest, planner_version)}"


def fingerprint_of(reason: str | None) -> str | None:
    """The fingerprint recorded on a retry reason, or ``None`` for a bare code."""
    value = reason or ""
    if FINGERPRINT_SEPARATOR not in value:
        return None
    return value.rpartition(FINGERPRINT_SEPARATOR)[2] or None


def reason_code(reason: str | None) -> str | None:
    """The stable code of a retry reason, fingerprint stripped."""
    value = (reason or "").strip()
    if not value:
        return None
    return value.split(FINGERPRINT_SEPARATOR, 1)[0] or None


def settlement_fingerprint(
    planner_version: str,
    *,
    entity_hint: int | None = None,
    text_digest: str | None = None,
) -> str:
    """Identity of the inputs a *terminal* verdict depended on.

    A terminal verdict is only final for the inputs that produced it. Three
    of them can change: the entity hint (the institution graph may learn the
    document's host after the verdict), the planner version (the rules may
    have changed) and the text digest (a re-acquired snapshot supersedes the
    bytes the verdict was read from; callers pass the latest snapshot's
    sha256, knowable from the row without re-reading the bytes). The digest
    component is appended only when a caller supplies one, so rows settled
    before it existed keep the ``plan_v<ver>:ent_<id>`` form and
    :func:`settlement_is_stale` treats a missing component as "baseline
    unknown": one re-decision records it, then the verdict is stable again.
    """
    entity = "none" if entity_hint is None else str(int(entity_hint))
    fingerprint = f"plan_v{planner_version}:ent_{entity}"
    if text_digest:
        fingerprint += f":txt_{(text_digest or '')[:12]}"
    return fingerprint


def settlement_planner_version(reason: str | None) -> str | None:
    """The planner version recorded in a settlement fingerprint, if any.

    ``None`` for a bare code or an attempt fingerprint (``<digest>:plan_v6``):
    neither identifies the rules a terminal verdict was decided under.
    """
    stored = fingerprint_of(reason)
    if stored is None:
        return None
    head, _, _ = stored.partition(":")
    if not head.startswith("plan_v"):
        return None
    return head[len("plan_v") :] or None


def reason_with_settlement(
    reason: str,
    *,
    planner_version: str,
    entity_hint: int | None = None,
    text_digest: str | None = None,
) -> str:
    """Attach the settlement fingerprint to a terminal verdict's ledger reason."""
    fingerprint = settlement_fingerprint(
        planner_version, entity_hint=entity_hint, text_digest=text_digest
    )
    return f"{reason}{FINGERPRINT_SEPARATOR}{fingerprint}"


def settlement_is_stale(
    reason: str | None,
    *,
    planner_version: str,
    entity_hint: int | None = None,
    text_digest: str | None = None,
    terminal_refusal: bool = False,
) -> bool:
    """Did an input behind a settled verdict change since it was recorded?

    ``reason`` is the ledger's ``last_reason``. A recorded fingerprint is
    compared component by component (planner version, entity hint, and text
    digest when the caller supplies the current one): equal means the same
    inputs, so re-reading cannot help; different means one re-decision is
    justified. A verdict settled before fingerprints existed carries none:
    it is assumed to have been decided without an entity, so only a newly
    available hint re-opens it (a version alone cannot prove staleness for a
    row that never recorded which version decided it). A fingerprint without
    a text component likewise has no text baseline: a caller that knows the
    current digest re-opens it once, and the re-decision records the digest.

    ``terminal_refusal`` marks a document whose persisted plan reason is an
    admission refusal (:func:`is_admission_refusal`). That verdict is about the
    text, so an entity hint learned later is not one of its inputs and never
    re-opens it: the settlement is compared on the planner version alone. A
    pre-fingerprint row stays settled (nothing recorded that a re-read could
    improve), and a row fingerprinted to an *attempt* on other bytes is never
    trusted as a settlement of these inputs.
    """
    stored = fingerprint_of(reason)
    if terminal_refusal:
        if stored is None:
            return False
        return settlement_planner_version(reason) != planner_version
    if stored is None:
        return entity_hint is not None or text_digest is not None
    parts = stored.split(":")
    if not parts or not parts[0].startswith("plan_v"):
        # An attempt fingerprint (``<digest>:plan_v<ver>``) names other bytes'
        # read, never a settlement of these inputs.
        return True
    entity = "none" if entity_hint is None else str(int(entity_hint))
    if parts[0] != f"plan_v{planner_version}":
        return True
    if len(parts) < 2 or parts[1] != f"ent_{entity}":
        return True
    text_part = next((part for part in parts[2:] if part.startswith("txt_")), None)
    if text_part is not None:
        return text_digest is not None and text_part != f"txt_{(text_digest or '')[:12]}"
    # No recorded text baseline: one re-decision records it.
    return text_digest is not None


def is_admission_refusal(reason: str | None) -> bool:
    """Is a persisted plan reason one of the admission gates' refusals?

    A refusal is a terminal content answer (``not_mlt_relevant`` /
    ``no_mlt_programme``), with or without a planner stamp or fingerprint.
    """
    code = reason_code(reason) or ""
    return code.startswith(ADMISSION_REFUSAL_REASONS)


def is_terminal_plan_reason(reason: str | None, *, state: str | None = None) -> bool:
    """Is a persisted planning outcome terminal (settle, never retry)?

    ``needs_review`` is terminal whatever its reason: the document is parked
    in the human queue and only a person (or an explicit ``--force`` run)
    moves it. The codes in :data:`TERMINAL_PLAN_REASONS` are the planner's
    answer about the document's content. The planner version stamp
    (``<code>|plan_v1``) is stripped before matching, and a T3 park
    (``t3_needs_review:<reason>``) is terminal because it is already parked.
    """
    if state == "needs_review":
        return True
    code = (reason or "").strip().split("|", 1)[0]
    if not code:
        return False
    if code.startswith(T3_PARK_PREFIX):
        return True
    return code in TERMINAL_PLAN_REASONS


def settle_terminal(
    documents: Any,
    document: Any,
    *,
    reason: str | None = None,
    stages: Iterable[str] = ("plan",),
    park_reason: str | None = None,
) -> bool:
    """Settle a terminal verdict: mark the ledger row, keep the decision.

    A terminal outcome is not a host condition, so advancing a backoff row
    would only postpone the same answer. Deleting the row would be worse: the
    retry queue treats "no row" as "never retried = due now", so the document
    would be re-read every cycle. Every given stage's row is therefore kept and
    marked ``terminal`` (:meth:`DocumentsRepo.settle_retry`), which the retry
    queue excludes until ``--force``, a human decision, or a planning-pass
    re-open (a changed settlement input: entity hint or planner version)
    clears it. When ``park_reason`` is set the document is moved to the human
    queue (unless a human already decided it). Returns whether the park was
    written.
    """
    if document is None:
        return False
    document_id = int(getattr(document, "id", 0) or 0)
    for stage in stages:
        documents.settle_retry(document_id, stage=stage, reason=reason)
    if park_reason is None:
        return False
    return park_document(documents, document, reason=park_reason)


def park_document(documents: Any, document: Any, *, reason: str) -> bool:
    """Move a document to the honest human queue unless a human already decided.

    The retry machinery never overwrites a decision recorded in ``review_audit``
    (``has_human_review``): a person's link or exclusion survives every later
    automatic failure. Returns whether the park was written.
    """
    setter = getattr(documents, "set_plan", None)
    if not callable(setter) or document is None:
        return False
    document_id = int(getattr(document, "id", 0) or 0)
    checker = getattr(documents, "has_human_review", None)
    if callable(checker) and checker(document_id):
        return False
    try:
        setter(
            document_id,
            extraction_family=getattr(document, "extraction_family", None),
            entity_id=getattr(document, "entity_id", None),
            plan_state="needs_review",
            plan_reason=reason,
            role=getattr(document, "role", None),
        )
        return True
    except Exception as exc:  # observability must not mask the original failure
        logger.warning("could not persist retry-exhausted park on document: %s", exc)
        return False


@dataclass(frozen=True)
class BoundSettlement:
    """What :func:`settle_at_bound` did with one retry row.

    ``settled`` is False when the row still has budget (or there is no row);
    ``parked`` is True only when the document was actually moved to the human
    queue (a human decision standing in the way reports ``settled`` without
    ``parked``).
    """

    settled: bool = False
    parked: bool = False


def settle_at_bound(
    documents: Any,
    document: Any,
    record: Any | None,
    *,
    reason: str | None = None,
    planner_version: str | None = None,
    text_digest: str | None = None,
    park_reason: str | None = None,
) -> BoundSettlement:
    """Settle one retry row that has spent its bound: terminal, never limbo.

    The single mechanism every stage uses at its bound (acquire, plan, and the
    acquire leg of extract). A row at ``attempts >= max_attempts`` is an
    answer, not remaining work: it is marked ``terminal`` with its last reason
    (``reason`` overrides it when the caller mapped the code, e.g.
    ``family_undetected_text`` -> ``family_undetected_exhausted``), carrying
    the settlement fingerprint when ``planner_version`` is known so a changed
    input can still justify one re-decision. ``park_reason`` moves the
    document to the human queue unless a person already decided it.

    Rows below the bound are untouched (``BoundSettlement()``): the next
    failure is still a real attempt with backoff. Idempotent: settling an
    already-terminal row writes the same state and never adds an attempt.
    """
    if record is None or document is None or not is_exhausted(record):
        return BoundSettlement()
    parked = False
    if park_reason is not None:
        parked = park_document(documents, document, reason=park_reason)
    code = reason or reason_code(getattr(record, "last_reason", None))
    settlement = (
        reason_with_settlement(
            code,
            planner_version=planner_version,
            entity_hint=getattr(document, "entity_id", None),
            text_digest=text_digest,
        )
        if code is not None and planner_version is not None
        else code
    )
    # The row being settled names its own stage: acquire and plan share this
    # mechanism without settling each other's ledger.
    stage = getattr(record, "stage", None) or "plan"
    settle_terminal(documents, document, reason=settlement, stages=(stage,))
    return BoundSettlement(settled=True, parked=parked)


def settle_exhausted(
    documents: Any,
    *,
    stages: Iterable[str],
    limit: int,
    planner_version: str | None = None,
) -> int:
    """Settle legacy rows that spent their bound but stayed non-terminal.

    Rows written before the bound was settled (or by a stage that only parked)
    keep queue slots and drain probes alive even though no attempt remains.
    One pass reads at most ``limit`` such rows and settles each through
    :func:`settle_at_bound` - the same mechanism as a fresh exhaustion, never a
    second one. Idempotent: a settled row no longer matches, so the next pass
    returns 0 and a long backlog drains one bounded page per pass. Returns the
    number of rows settled.
    """
    fetch = getattr(documents, "list_exhausted_retries", None)
    getter = getattr(documents, "get", None)
    if not callable(fetch) or not callable(getter):
        return 0
    settled = 0
    for record in fetch(stages=tuple(stages), limit=int(limit)):
        document = getter(int(getattr(record, "subject_id", 0) or 0))
        if document is None:
            continue
        if settle_at_bound(documents, document, record, planner_version=planner_version).settled:
            settled += 1
    return settled


def record_and_maybe_park(
    documents: Any,
    document: Any,
    *,
    stage: str,
    reason: str | None,
    park_reason: str,
    policy: RetryPolicy,
) -> Any | None:
    """Record one acquisition/plan failure; settle and park at the last attempt.

    One call site for acquire (document rows) and plan (document rows): the
    retry ledger is written first, and an exhausted budget is settled terminal
    with the document parked ``needs_review``. A human-decided document is
    never parked (but its retries still stay bounded by the ledger row).
    """
    if document is None:
        return None
    record = record_failure(
        documents,
        subject_id=int(document.id),
        stage=stage,
        reason=reason,
        policy=policy,
    )
    # A repository that cannot record a retry is treated as exhausted: park
    # exactly like the pre-retry code, never drop the failure silently.
    if record is None:
        park_document(documents, document, reason=park_reason)
    else:
        settle_at_bound(documents, document, record, park_reason=park_reason)
    return record


__all__ = [
    "ADMISSION_REFUSAL_REASONS",
    "BoundSettlement",
    "FAMILY_UNDETECTED_EXHAUSTED",
    "FAMILY_UNDETECTED_TEXT",
    "FINGERPRINT_SEPARATOR",
    "RETRY_BACKOFF",
    "RETRY_DUE",
    "RETRY_EXHAUSTED",
    "RETRY_TERMINAL",
    "T3_PARK_PREFIX",
    "TERMINAL_HTTP_STATUSES",
    "TERMINAL_PLAN_REASONS",
    "RetryConfigError",
    "RetryPolicy",
    "attempt_fingerprint",
    "clear_failure",
    "fingerprint_of",
    "is_admission_refusal",
    "is_exhausted",
    "is_terminal_http_status",
    "is_terminal_plan_reason",
    "park_document",
    "reason_code",
    "reason_with_fingerprint",
    "reason_with_settlement",
    "record_and_maybe_park",
    "record_failure",
    "retry_gate",
    "review_park_reason",
    "settle_at_bound",
    "settle_exhausted",
    "settle_terminal",
    "settlement_fingerprint",
    "settlement_is_stale",
    "settlement_planner_version",
]
