"""Typed records shared by the verifier, its runner and its metrics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

Verdict = Literal["supported", "contradicted", "absent", "wrong_field"]
FinalStatus = Literal["unverified", "supported", "rejected"]
VERDICTS: tuple[str, ...] = ("supported", "contradicted", "absent", "wrong_field")


@dataclass(frozen=True)
class ClaimView:
    """The verifier-visible projection of a claim.

    ``value`` is deliberately absent from the dataclass used to build prompts:
    the second pass must not anchor on the number the extractor produced.
    ``value`` is carried only for metrics/tests, never sent to the model.

    Row context (verify@v2): when the extractor resolved the quote against a
    table row, the claim's ``qualifier`` carries the row identifier the
    extractor used (``context_quote``) plus the resolved row identity
    (``row.row_label`` / ``row.column_header``) and, when available, the source
    spans of the context anchor and of the row. The context travels to the
    model so it can judge the *association* (does this value belong to this
    row/column?), and the spans widen the source window to cover that row.
    ``expected`` is the value type the predicate registry declares for the
    predicate (``count``, ``money+period``, ...) and ``description`` is the
    registry's one-sentence definition of the predicate, scope included
    (verify@v3); the verifier fills both in from ``config/predicates.yaml`` —
    the claim never supplies either, and an unknown predicate stays ``None``.

    Resolution scope (W7 span-scope): a long document repeats the same words on
    many pages, so the extractor may have resolved the quote by page or by
    section rather than by a table row. The claim's ``qualifier`` then carries
    ``resolution_scope`` (``document | row | page | section``), the page number
    (``scope_page_no``) and the page/section's span. The scope travels in the
    field payload so a page-scoped quote is judged with that fact on the table,
    not treated as a bare suspicious quote, and the scope span widens the
    source window like a row span does.

    Institution attribution: when the extractor identified the institution the
    resolved table row belongs to, ``qualifier.institution`` carries its printed
    name (with ``institution_char_start``/``institution_char_end``). It is the
    one row identifier the payload sends as ``context``: a raw context anchor
    can name a header or a neighbouring block, the institution cannot.
    """

    key: str
    predicate: str
    quote: str
    char_start: int
    char_end: int
    claim_id: int | None = None
    value: Any = None
    context: str | None = None
    row_label: str | None = None
    column_header: str | None = None
    institution: str | None = None
    context_span: tuple[int, int] | None = None
    row_span: tuple[int, int] | None = None
    #: The table header row's span (verify-phase1 Fix 3): widens the seed
    #: window like the row span so interleaved label↔value association is
    #: visible in the window, however far the print interleaves them.
    header_span: tuple[int, int] | None = None
    institution_span: tuple[int, int] | None = None
    resolution_scope: str | None = None
    scope_page: int | None = None
    scope_span: tuple[int, int] | None = None
    expected: str | None = None
    description: str | None = None
    #: True only for an ``exam.state`` claim the deterministic extraction
    #: guard passed (stamped ``exam_state_guard=passed`` on the qualifier).
    #: The guard is the ratified decider for that predicate, so the verifier
    #: never flips such a claim through wrong_field repair.
    exam_state_guard_passed: bool = False
    #: Money derivation evidence (verify@v7): where the claim's currency and
    #: period came from when they are not printed in the quote span, plus the
    #: borrowed token verbatim and its span. A ``document_single_token``
    #: currency satisfies the printed-currency requirement exactly as a span
    #: token would — span-local absence beside it is not rejection grounds.
    currency_source: str | None = None
    currency_token: str | None = None
    currency_span: tuple[int, int] | None = None
    period_source: str | None = None
    period_token: str | None = None
    period_span: tuple[int, int] | None = None

    @classmethod
    def from_claim(cls, claim: Any, *, key: str | None = None) -> ClaimView:
        get = (
            claim.get
            if isinstance(claim, dict)
            else lambda name, default=None: getattr(claim, name, default)
        )
        claim_id = get("id")
        start = int(get("char_start") or 0)
        end = int(get("char_end") or start)
        predicate = str(get("predicate", ""))
        qualifier = get("qualifier") or {}
        if not isinstance(qualifier, Mapping):  # pragma: no cover - malformed claim
            qualifier = {}
        row = qualifier.get("row") or {}
        if not isinstance(row, Mapping):  # pragma: no cover - malformed qualifier
            row = {}
        context_span = _span_of(qualifier, "context_char_start", "context_char_end")
        row_span = _span_of(qualifier, "row_char_start", "row_char_end")
        scope_page = qualifier.get("scope_page_no")
        return cls(
            key=key or (str(claim_id) if claim_id is not None else f"{predicate}:{start}:{end}"),
            predicate=predicate,
            quote=str(get("quote") or ""),
            char_start=start,
            char_end=end,
            claim_id=int(claim_id) if claim_id is not None else None,
            value=get("value"),
            context=_text_or_none(qualifier.get("context_quote")),
            row_label=_text_or_none(row.get("row_label")),
            column_header=_text_or_none(row.get("column_header")),
            institution=_text_or_none(qualifier.get("institution")),
            context_span=context_span,
            row_span=row_span,
            header_span=(
                _span_of(qualifier, "row_header_char_start", "row_header_char_end")
                or _span_of(qualifier, "header_char_start", "header_char_end")
            ),
            institution_span=_span_of(qualifier, "institution_char_start", "institution_char_end"),
            resolution_scope=_text_or_none(qualifier.get("resolution_scope")),
            scope_page=(
                int(scope_page)
                if isinstance(scope_page, int) and not isinstance(scope_page, bool)
                else None
            ),
            scope_span=_span_of(qualifier, "scope_char_start", "scope_char_end"),
            exam_state_guard_passed=qualifier.get("exam_state_guard") == "passed",
            currency_source=_text_or_none(qualifier.get("currency_source")),
            currency_token=_text_or_none(qualifier.get("currency_token")),
            currency_span=_span_of(
                qualifier, "currency_token_char_start", "currency_token_char_end"
            ),
            period_source=_text_or_none(qualifier.get("period_source")),
            period_token=_text_or_none(qualifier.get("period_token")),
            period_span=_span_of(qualifier, "period_token_char_start", "period_token_char_end"),
        )


def _text_or_none(value: Any) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


def _span_of(source: Mapping[str, Any], start_key: str, end_key: str) -> tuple[int, int] | None:
    start, end = source.get(start_key), source.get(end_key)
    if start is None or end is None:
        return None
    try:
        return int(start), int(end)
    except (TypeError, ValueError):  # pragma: no cover - malformed qualifier
        return None


@dataclass(frozen=True)
class VerificationDecision:
    key: str
    claim_id: int | None
    status: FinalStatus
    verdict: Verdict | None = None
    reason: str | None = None
    #: The deciding judgement's own reason text (the repair judgement's
    #: ``reason`` on a repair decision, else the first-pass judgement's).
    #: ``reason`` stays the stable coded string; ``rationale`` carries the
    #: model's stated why into the verification notes, never only the code.
    rationale: str | None = None
    repair_attempted: bool = False
    corrected_quote: str | None = None
    prompt_version: str = ""
    verified_by: str | None = None
    expected_type: str | None = None
    row_context: bool = False
    #: The printed expression a deterministic unit conversion came from
    #: ("four years" for a months field). Recorded for review on the
    #: verification notes; the claim itself is never mutated.
    derived_from: str | None = None
    #: The overlapping predicate the repair said the value belongs to, when
    #: that move was validated (schema accepts the value, quote resolves).
    belongs_to: str | None = None
    #: Every validated overlapping predicate the value belongs to (the full
    #: accepted group from ``_overlap_move``), stamped in the verification
    #: notes so a group move never reads as a bare ``belongs_to_overlap``
    #: with a null target.
    belongs_to_group: tuple[str, ...] = ()
    #: ``config/models.yaml:profiles.verify.policy_version`` in force for this
    #: decision. Empty only on records built outside a loaded policy (legacy
    #: test doubles); every decision the verifier itself mints is stamped.
    policy_version: str = ""
    #: Structured borrowed-money derivation evidence for a deterministic
    #: ``money_evidence_policy`` support (currency source/token/span +
    #: period source/token/span): carried onto the verification notes so
    #: the verdict is reconstructable without reopening the claim.
    money_evidence: dict[str, Any] | None = None
    #: Provenance linkage stamped by the pending-claim runner
    #: (verify-phase2 Fix 4): which extraction/snapshot/document the claim
    #: came from, so a verify-only run's per-document quality stats group
    #: by document instead of emitting one null-id record per rejected
    #: claim. ``None`` on decisions minted outside the runner.
    extraction_id: int | None = None
    snapshot_id: int | None = None
    document_id: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "claim_id": self.claim_id,
            "status": self.status,
            "verdict": self.verdict,
            "reason": self.reason,
            "rationale": self.rationale,
            "repair_attempted": self.repair_attempted,
            "corrected_quote": self.corrected_quote,
            "prompt_version": self.prompt_version,
            "policy_version": self.policy_version,
            "verified_by": self.verified_by,
            "expected_type": self.expected_type,
            "row_context": self.row_context,
            "derived_from": self.derived_from,
            "belongs_to": self.belongs_to,
            "belongs_to_group": list(self.belongs_to_group),
            "money_evidence": self.money_evidence,
            "extraction_id": self.extraction_id,
            "snapshot_id": self.snapshot_id,
            "document_id": self.document_id,
        }


@dataclass
class VerificationRun:
    decisions: list[VerificationDecision] = field(default_factory=list)
    calls: int = 0
    repairs: int = 0
    estimated_cost_usd: float = 0.0
    budget_exhausted: bool = False
    error: str | None = None
    #: Live claims the re-verification sweep reset to unverified before
    #: draining this run (verify-phase1 Fix 5); 0 when the sweep is off.
    swept: int = 0

    def counts(self) -> dict[str, int]:
        counts = {
            "attempted": len(self.decisions),
            "supported": 0,
            "rejected": 0,
            "unverified": 0,
            "swept": self.swept,
        }
        for decision in self.decisions:
            counts[decision.status] += 1
        counts["calls"] = self.calls
        counts["repairs"] = self.repairs
        return counts

    def as_dict(self) -> dict[str, Any]:
        return {
            "counts": self.counts(),
            "calls": self.calls,
            "repairs": self.repairs,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "budget_exhausted": self.budget_exhausted,
            "error": self.error,
            "decisions": [decision.as_dict() for decision in self.decisions],
        }
