"""Value types for the bounded gap-fill stage.

A *gap* is an UNKNOWN field outcome from the latest extraction of a snapshot
(``extractions.structure_json.outcomes``): the field produced no claim and the
model gave an abstain reason. The stage's whole job is to find the missing
source, never to invent the value:

* if the answer is in a document we already hold, emit a targeted
  re-extraction request (question + page/section hint) that runs through the
  normal extract -> validate -> claim path;
* otherwise append the discovered candidate URL to the crawl frontier so the
  normal crawl -> acquire -> extract path handles it.

There is deliberately no ``value`` field anywhere in this module: by
construction the agent cannot inject a claim value.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

Action = Literal["search", "fetch", "candidate", "reextract", "stop"]
GapStatus = Literal["reextract_requested", "frontier_appended", "stopped"]


class GapfillUnavailable(RuntimeError):
    """A backend the stage cannot run without is unavailable.

    Raised by the planner/searcher when the model or search endpoint cannot
    answer. The stage applies ``policy.on_unavailable``: ``fail`` (default)
    fails the run visibly, ``skip`` records the reason per gap and continues.
    """


@dataclass(frozen=True)
class Gap:
    """One UNKNOWN field outcome plus the document/entity context around it."""

    snapshot_id: int
    extraction_id: int
    document_id: int
    entity_id: int | None
    entity_name: str | None
    url: str | None
    domain: str | None
    document_kind: str | None
    family: str
    field: str
    predicate: str | None
    outcome: str
    reason_code: str | None
    reason_text: str | None
    window: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    #: True only when this gap was collected because its planning cooldown
    #: elapsed (a due cooled pair requeued for one more bounded attempt),
    #: never for a normal gap. The stage summary counts these distinctly.
    cooldown_due: bool = False

    @property
    def gap_id(self) -> str:
        """Stable id: the same snapshot/field re-collected maps to one request."""
        key = f"{self.snapshot_id}:{self.extraction_id}:{self.field}:{self.window}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "snapshot_id": self.snapshot_id,
            "extraction_id": self.extraction_id,
            "document_id": self.document_id,
            "entity_id": self.entity_id,
            "entity_name": self.entity_name,
            "url": self.url,
            "domain": self.domain,
            "document_kind": self.document_kind,
            "family": self.family,
            "field": self.field,
            "predicate": self.predicate,
            "outcome": self.outcome,
            "reason_code": self.reason_code,
            "reason_text": self.reason_text,
            "window": self.window,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "cooldown_due": self.cooldown_due,
        }


@dataclass(frozen=True)
class AgentDecision:
    """One planner decision. It can name a query/URL, never a value."""

    action: Action
    query: str | None = None
    url: str | None = None
    question: str | None = None
    hint: str | None = None
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "query": self.query,
            "url": self.url,
            "question": self.question,
            "hint": self.hint,
            "reason": self.reason,
        }


@dataclass
class Visit:
    """One fetched URL, as recorded in the per-gap artifact."""

    step: int
    url: str
    final_url: str
    status: int
    tier: str
    text_chars: int
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "url": self.url,
            "final_url": self.final_url,
            "status": self.status,
            "tier": self.tier,
            "text_chars": self.text_chars,
            "error": self.error,
        }


@dataclass
class StepRecord:
    """One planner decision, persisted verbatim as an incident.

    ``consumed`` is the budget accounting: a repeated query/URL is a cheap
    observation (``consumed=False``) and never burns a step.
    """

    step: int
    action: Action
    decision: dict[str, Any]
    consumed: bool = True
    query: str | None = None
    results: list[str] = field(default_factory=list)
    url: str | None = None
    status: int | None = None
    tier: str | None = None
    text_chars: int = 0
    text_slice: str = ""
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "action": self.action,
            "decision": self.decision,
            "consumed": self.consumed,
            "query": self.query,
            "results": list(self.results),
            "url": self.url,
            "status": self.status,
            "tier": self.tier,
            "text_chars": self.text_chars,
            "text_slice": self.text_slice,
            "reason": self.reason,
        }


@dataclass
class GapState:
    """Mutable state handed to the planner between steps.

    ``steps`` is the audit trail; the planner only sees the bounded view
    (:meth:`planner_view`), never the whole document text.
    """

    gap: Gap
    context_text: str
    context_hint: str | None
    held_urls: frozenset[str]
    max_steps: int
    max_queries: int
    max_fetches: int
    max_text_chars: int
    max_observations: int = 0
    programme: str | None = None
    field_label: str | None = None
    field_description: str | None = None
    query_anchor: str | None = None
    #: Wall-clock budget and the time already spent, refreshed by the agent
    #: before every planner call so the planner sees an honest remainder.
    max_seconds: float = 0.0
    elapsed_s: float = 0.0
    queries: list[str] = field(default_factory=list)
    search_results: list[str] = field(default_factory=list)
    visits: list[Visit] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    #: Normalised URL -> reason for bytes the agent fetched but could not read
    #: (an unsupported content type). Fetching one of these again is forbidden,
    #: not merely a duplicate: the live run re-fetched one PDF seven times.
    unreadable_urls: dict[str, str] = field(default_factory=dict)
    #: Normalised off-domain URL -> the one allowed domain. A proposal here is
    #: a recorded hard negative, not a stop: the planner can still recover.
    off_domain_urls: dict[str, str] = field(default_factory=dict)
    #: The registrable domain the domain policy allows ("" = no restriction).
    allowed_domain: str = ""
    #: Candidate URLs already queued on the frontier this gap.
    appended_urls: list[str] = field(default_factory=list)
    #: Queries that returned zero results. A repeat is refused and the agent
    #: reformulates from the anchor instead of re-sending it.
    empty_queries: list[str] = field(default_factory=list)
    #: Consecutive duplicate observations. The agent stops at
    #: ``max_consecutive_duplicates_per_gap`` instead of burning the whole
    #: observation budget on one repeated decision.
    duplicate_streak: int = 0
    last_url: str | None = None
    last_text: str = ""
    last_status: int | None = None

    @property
    def steps_used(self) -> int:
        """Effective steps only: duplicate observations never consume budget."""
        return sum(1 for step in self.steps if step.consumed)

    @property
    def observations_used(self) -> int:
        return sum(1 for step in self.steps if not step.consumed)

    @property
    def queries_used(self) -> int:
        return len(self.queries)

    @property
    def fetches_used(self) -> int:
        return len(self.visits)

    @property
    def steps_left(self) -> int:
        return max(0, self.max_steps - self.steps_used)

    def hard_negatives(self) -> list[str]:
        """What the planner already tried, stated as a prohibition.

        The live run kept re-issuing the identical query and re-fetching the
        same URL while the duplicate feedback sat in the observations list as
        neutral prose. These lines are explicit "do not repeat" negatives; an
        unreadable URL is listed as forbidden, never as a retry candidate.
        """
        lines: list[str] = [
            f"you already fetched {url} and it was UNREADABLE ({reason}) - never fetch it again"
            for url, reason in self.unreadable_urls.items()
        ]
        lines.extend(
            f"{url} is OFF-DOMAIN - stay on {domain}; never fetch or queue it"
            for url, domain in self.off_domain_urls.items()
        )
        lines.extend(
            f'you already searched "{query}" - do not repeat this query'
            for query in self.queries
            if query not in self.empty_queries
        )
        lines.extend(
            f'your search "{query}" returned ZERO results - reformulate it from the '
            "QUERY ANCHOR or try another source; never repeat it"
            for query in self.empty_queries
        )
        seen: set[str] = set()
        for visit in self.visits:
            for url in (visit.url, visit.final_url):
                if not url or url in seen:
                    continue
                seen.add(url)
                detail = f"status={visit.status}"
                if visit.error:
                    detail += f", {visit.error}"
                lines.append(f"you already fetched {url} ({detail}) - do not fetch it again")
        lines.extend(
            f"you already queued {url} as a candidate - do not name it again"
            for url in self.appended_urls
        )
        return lines

    def planner_view(self) -> dict[str, Any]:
        """The bounded prompt payload: gap, held context slice, work so far."""
        return {
            **self.gap.as_dict(),
            "context_hint": self.context_hint,
            "context_slice": slice_text(
                self.context_text, [self.gap.field, self.gap.predicate or ""], self.max_text_chars
            ),
            "programme": self.programme,
            "field_label": self.field_label,
            "field_description": self.field_description,
            "query_anchor": self.query_anchor,
            "allowed_domain": self.allowed_domain,
            "held_urls": sorted(self.held_urls),
            "queries": list(self.queries),
            "empty_queries": list(self.empty_queries),
            "search_results": list(self.search_results),
            "visited": [visit.as_dict() for visit in self.visits],
            "observations": [
                {
                    "action": step.action,
                    "query": step.query,
                    "url": step.url,
                    "reason": step.reason,
                }
                for step in self.steps
                if not step.consumed
            ],
            "hard_negatives": self.hard_negatives(),
            "duplicate_streak": self.duplicate_streak,
            "last_url": self.last_url,
            "last_status": self.last_status,
            "last_page_slice": self.last_text,
            "steps_left": self.steps_left,
            "seconds_left": max(0.0, round(self.max_seconds - self.elapsed_s, 1)),
            "queries_left": max(0, self.max_queries - self.queries_used),
            "fetches_left": max(0, self.max_fetches - self.fetches_used),
        }


@dataclass(frozen=True)
class ReextractionRequest:
    """A targeted re-extraction: question + hint, never a value."""

    gap_id: str
    snapshot_id: int
    extraction_id: int
    document_id: int
    entity_id: int | None
    family: str
    field: str
    predicate: str | None
    question: str
    hint: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "snapshot_id": self.snapshot_id,
            "extraction_id": self.extraction_id,
            "document_id": self.document_id,
            "entity_id": self.entity_id,
            "family": self.family,
            "field": self.field,
            "predicate": self.predicate,
            "question": self.question,
            "hint": self.hint,
        }


@dataclass
class GapResult:
    """Outcome of one gap. ``frontier_urls`` and ``reextract`` are the only
    side-effect requests the stage may apply; there is no value channel."""

    gap: Gap
    status: GapStatus
    reason: str
    steps: list[StepRecord] = field(default_factory=list)
    frontier_urls: list[str] = field(default_factory=list)
    reextract: ReextractionRequest | None = None
    request_id: int | None = None
    #: True only when the sink actually queued the request as pending. False
    #: means the row was already pending or its bounded attempts are spent:
    #: the run summary must not count it as queued work.
    reextract_queued: bool = False
    request_status: str | None = None
    request_attempts: int | None = None
    #: Why a request was settled failed (``field_exhausted``,
    #: ``missing_parse_cache``, ...) so the summary counts failures by reason.
    request_failure_reason: str | None = None
    #: The sink settled the request ``failed`` but attempts remain under the
    #: bound: the gap is retryable next cycle, not terminal (CR-67 agent
    #: level; the PG ``ON CONFLICT``/attempt accounting is the W2-B seam).
    request_retryable: bool = False
    frontier_refs: list[str] = field(default_factory=list)
    #: Wall time the agent spent on this gap (the time budget's audit trail).
    seconds_used: float = 0.0

    @property
    def steps_used(self) -> int:
        """Effective steps only; repeated-work observations are not steps."""
        return sum(1 for step in self.steps if step.consumed)

    @property
    def progressed(self) -> bool:
        """True when the gap produced durable work this run.

        A refused re-extraction (row already pending, or its bounded attempts
        are spent) and a stop with no side effect are outcomes, never effective
        work: counting them made an exhausted gap look processed every cycle
        while it could never queue anything.
        """
        if self.frontier_refs or self.frontier_urls:
            return True
        return self.reextract is not None and self.reextract_queued

    def as_dict(self) -> dict[str, Any]:
        return {
            "gap": self.gap.as_dict(),
            "status": self.status,
            "reason": self.reason,
            "steps": [step.as_dict() for step in self.steps],
            "frontier_urls": list(self.frontier_urls),
            "frontier_refs": list(self.frontier_refs),
            "reextract": self.reextract.as_dict() if self.reextract else None,
            "request_id": self.request_id,
            "reextract_queued": self.reextract_queued,
            "request_status": self.request_status,
            "request_attempts": self.request_attempts,
            "request_failure_reason": self.request_failure_reason,
            "seconds_used": round(self.seconds_used, 3),
        }


def slice_text(text: str, needles: list[str], max_chars: int) -> str:
    """A bounded slice of ``text`` centred on the first needle found.

    Long pages are never stored whole: the artifact keeps one window around the
    field/predicate token (or the head when neither occurs), so an incident is
    small, reviewable and still shows the model what it decided on.
    """
    if max_chars <= 0 or not text:
        return ""
    if len(text) <= max_chars:
        return text
    lowered = text.lower()
    index = -1
    for needle in needles:
        token = (needle or "").strip().lower()
        if not token:
            continue
        # A schema field is snake_case but prose says "NAAC grade": try the
        # literal token and its spaced reading before giving up.
        for candidate in (token, token.replace("_", " "), token.rsplit(".", 1)[-1]):
            index = lowered.find(candidate)
            if index >= 0:
                break
        if index >= 0:
            break
    if index < 0:
        return text[:max_chars]
    start = max(0, index - max_chars // 3)
    return text[start : start + max_chars]
