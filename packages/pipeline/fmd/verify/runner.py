"""The pending-claim verification queue (``fmd verify``).

Claims are grouped by ``extraction_id`` so the verifier can reuse the source
text of the page they came from. Ordering is deterministic (extraction id, then
claim id); a run that hits its budget cap leaves the remainder ``unverified`` and
``budget_exhausted`` is surfaced in the run summary instead of being hidden.

Verify-phase2 Fix 4: every decision is stamped with its extraction /
snapshot linkage (so per-document quality stats group verify work by
document), a progress line is emitted every ``progress_every_claims``
decided claims (log line + parseable JSON counts line for the pipeline
progress accumulator), and ``record_summary`` reports EVERY decision as a
QS-shaped outcome — not only rejections.
"""

from __future__ import annotations

import contextlib
import json
import logging
from dataclasses import replace
from typing import Any

from fmd.llm.serving import ServerPhase
from fmd.verify.policy import VerifyPolicy
from fmd.verify.types import VerificationDecision, VerificationRun
from fmd.verify.verifier import Verifier

logger = logging.getLogger(__name__)


def resolve_queue_limit(limit: int | None, policy: Any) -> int | None:
    """Resolve the pending-claim intake from the CLI override or verify policy.

    ``limit=None`` (the default) drains up to ``policy.max_claims_per_run`` —
    the same ``config/models.yaml:profiles.verify`` cap the verifier itself
    enforces — instead of a second hardcoded queue cap that silently truncates
    a larger backlog. A non-positive policy cap means uncapped (``None``: no
    LIMIT clause). A caller that supplies ``limit`` explicitly bounds intake
    to that value while the policy caps how many claims the verifier judges.
    """
    if limit is not None:
        return limit
    cap = getattr(policy, "max_claims_per_run", None)
    if cap is None:
        # A verifier stub without a policy still drains under the policy's
        # declared default cap, never an invented 500.
        cap = VerifyPolicy().max_claims_per_run
    cap = int(cap)
    return cap if cap > 0 else None


def verify_pending(
    *,
    claims: Any,
    extractions: Any,
    verifier: Verifier,
    limit: int | None = None,
    server_phase: ServerPhase | None = None,
    progress_every: int | None = None,
) -> VerificationRun:
    """Drain the unverified claims, owning the local text model when needed.

    ``limit=None`` (default) takes the queue cap from the verify policy via
    :func:`resolve_queue_limit`; an explicit ``limit`` overrides intake only.
    Callers report the still-unverified remainder via ``record_summary``'s
    ``remaining`` so a truncated backlog is never silent.

    ``server_phase`` is the text-model server window for a local provider: it
    is entered only when there is at least one pending claim (an empty queue
    never loads a model) and stopped on every exit path.

    ``progress_every`` overrides the policy cadence (claims between interim
    progress lines; ``0`` disables). Default: the verify policy's
    ``progress_every_claims`` (50 when unconfigured).
    """
    combined = VerificationRun()
    # Re-verification sweep (verify-phase1 Fix 5): when configured, stale
    # live verdicts reset to unverified first (counted `swept`), then the
    # normal pending queue below drains them — one autonomous run, no
    # hand-sequencing. Off unless sweep_before_policy_version is set.
    threshold = getattr(getattr(verifier, "policy", None), "sweep_before_policy_version", None)
    resetter = getattr(claims, "reset_stale_verifications", None)
    if threshold and resetter is not None:
        combined.swept = int(resetter(str(threshold)))
        if combined.swept:
            logger.info(
                "verifier sweep reset %s live claim(s) stamped before %s to unverified",
                combined.swept,
                threshold,
            )
    cap = resolve_queue_limit(limit, getattr(verifier, "policy", None))
    pending = claims.list_unverified(limit=cap)
    verifier.start_run()

    grouped: dict[int, list[Any]] = {}
    for claim in pending:
        grouped.setdefault(int(claim.extraction_id), []).append(claim)

    if progress_every is None:
        progress_every = int(
            getattr(getattr(verifier, "policy", None), "progress_every_claims", 50) or 0
        )
    progress_counts = {"considered": 0, "verified": 0, "verification_rejected": 0, "unverified": 0}
    progress_reported_at = 0

    def _report_progress(decisions: list[VerificationDecision]) -> None:
        nonlocal progress_reported_at
        for decision in decisions:
            progress_counts["considered"] += 1
            if decision.status == "supported":
                progress_counts["verified"] += 1
            elif decision.status == "rejected":
                progress_counts["verification_rejected"] += 1
            else:
                progress_counts["unverified"] += 1
            if progress_every <= 0:
                continue
            if progress_counts["considered"] - progress_reported_at < progress_every:
                continue
            progress_reported_at = progress_counts["considered"]
            logger.info(
                "verify progress: considered=%s verified=%s verification_rejected=%s unverified=%s",
                progress_counts["considered"],
                progress_counts["verified"],
                progress_counts["verification_rejected"],
                progress_counts["unverified"],
            )
            # The pipeline progress accumulator reads cumulative JSON counts
            # lines off the stage child's stdout, so a long verify stage shows
            # real claim-count progress in the run events, not just resource
            # samples. The final summary line remains authoritative.
            print(json.dumps({"counts": dict(progress_counts)}, sort_keys=True), flush=True)

    phase = server_phase() if pending and server_phase is not None else contextlib.nullcontext()
    with phase:
        for position, extraction_id in enumerate(sorted(grouped)):
            group = sorted(grouped[extraction_id], key=lambda claim: int(claim.id))
            extraction = extractions.get(extraction_id)
            if extraction is None:
                missing = [
                    _unverified(claim, "missing_extraction_text", verifier, extraction_id)
                    for claim in group
                ]
                combined.decisions.extend(missing)
                _report_progress(missing)
                continue
            run = verifier.verify_claims(group, text=extraction.text)
            snapshot_id = _int_or_none(getattr(extraction, "snapshot_id", None))
            document_id = _int_or_none(getattr(extraction, "document_id", None))
            stamped = [
                replace(
                    decision,
                    extraction_id=int(extraction_id),
                    snapshot_id=snapshot_id,
                    document_id=document_id,
                )
                for decision in run.decisions
            ]
            combined.decisions.extend(stamped)
            combined.calls += run.calls
            combined.repairs += run.repairs
            combined.estimated_cost_usd += run.estimated_cost_usd
            combined.budget_exhausted = combined.budget_exhausted or run.budget_exhausted
            combined.error = combined.error or run.error
            _report_progress(stamped)
            if run.budget_exhausted:
                # The cap is per run: stop before reading more pages and say so
                # for every claim that was never looked at.
                remaining = [
                    claim
                    for later in sorted(grouped)[position + 1 :]
                    for claim in sorted(grouped[later], key=lambda item: int(item.id))
                ]
                untouched = [
                    _unverified(claim, "budget_exhausted", verifier, int(claim.extraction_id))
                    for claim in remaining
                ]
                combined.decisions.extend(untouched)
                _report_progress(untouched)
                logger.warning(
                    "verifier budget exhausted after %s claims; %s claims stay unverified",
                    len(combined.decisions) - len(untouched),
                    len(untouched),
                )
                break

    return combined


def record_summary(summary: Any, run: VerificationRun, *, remaining: int | None = None) -> None:
    """Attach verified/unverified counts and the pending remainder to a :class:`RunSummary`.

    ``remaining`` is the count of still-unverified claims after the run (from
    ``ClaimsRepo.count_unverified``), reported both as a top-level counter and
    in verifier metadata; ``None`` means unmeasured (UNKNOWN), never a 0.

    Every decision becomes a QS-shaped outcome (verify-phase2 Fix 4):
    ``claims=1`` plus its ``verified`` / ``unverified`` /
    ``verification_rejected`` increment and its extraction/snapshot
    linkage, so the logs manager can group verify-only work per document
    and compute ``verified_rate`` from the summary counts the run already
    reports. (Previously only rejections were appended — without linkage
    — so a verify-only run read claims=0, one null-id phantom document
    per rejection, and verified_rate=null despite verified claims.)
    """
    counts = run.counts()
    summary.bump("considered", counts["attempted"])
    summary.bump("verified", counts["supported"])
    summary.bump("verification_rejected", counts["rejected"])
    summary.bump("unverified", counts["unverified"])
    summary.bump("verifier_calls", run.calls)
    summary.bump("verifier_repairs", run.repairs)
    if counts.get("swept"):
        summary.bump("verifier_swept", counts["swept"])
    if remaining is not None:
        summary.counts["remaining"] = int(remaining)
    summary.metadata["verifier"] = {
        "estimated_cost_usd": round(run.estimated_cost_usd, 6),
        "budget_exhausted": run.budget_exhausted,
        "error": run.error,
        "swept": counts.get("swept", 0),
        "remaining": None if remaining is None else int(remaining),
    }
    for decision in run.decisions:
        outcome = decision.as_dict()
        outcome.update(
            {
                "outcome": decision.status,
                "claims": 1,
                "verified": 1 if decision.status == "supported" else 0,
                "unverified": 1 if decision.status == "unverified" else 0,
                "verification_rejected": 1 if decision.status == "rejected" else 0,
            }
        )
        summary.outcomes.append(outcome)


def _unverified(
    claim: Any, reason: str, verifier: Verifier, extraction_id: int | None = None
) -> VerificationDecision:
    return VerificationDecision(
        key=f"claim-{claim.id}",
        claim_id=int(claim.id),
        status="unverified",
        reason=reason,
        prompt_version=verifier.prompt.ref,
        verified_by=verifier.model,
        policy_version=getattr(getattr(verifier, "policy", None), "policy_version", "") or "",
        extraction_id=(
            int(extraction_id)
            if extraction_id is not None
            else _int_or_none(getattr(claim, "extraction_id", None))
        ),
        snapshot_id=_int_or_none(getattr(claim, "snapshot_id", None)),
        document_id=_int_or_none(getattr(claim, "document_id", None)),
    )


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


__all__ = ["record_summary", "resolve_queue_limit", "verify_pending"]
