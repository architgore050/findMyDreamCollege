"""Apply must not decode full binary bodies; apply cost is visible per doc.

No network, no Postgres: fake fetcher + in-memory frontier/store only.

* A PDF goes to the planner phase-a with ``text_sample=None`` (the existing
  deferred path) without ``FetchResult.text`` ever decoding its container
  bytes at apply time.
* A text payload reaches the planner as a bounded prefix sample (the
  planner's own ``text_sample_chars`` bound), not the whole body.
* Every apply records ``apply_ms`` in structured summary metadata
  (``metadata.crawl_apply``) — stored, deduped, abstained and failed
  alike — never relying on INFO logging reaching the console.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import UTC, datetime
from types import SimpleNamespace

from test_orchestrate_support import (
    FakeAdapter,
    FakeClock,
    FakeFetcher,
    FakeSource,
    MemoryDocuments,
    MemoryExtractions,
    MemorySnapshots,
    make_frontier,
    response,
)

from fmd.fetch.types import FetchResult, RobotsDecision
from fmd.orchestrate.crawl import Crawler
from fmd.orchestrate.ledger import RunSummary
from fmd.plan.planner import DocumentPlan, DocumentPlanner


class MemoryStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def put(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        self.blobs.setdefault(digest, data)
        return digest

    def get(self, digest: str) -> bytes:
        return self.blobs[digest]

    def path_for(self, digest: str) -> str:
        return f"memory://{digest}"


class CapturingPlanner:
    """Minimal planner recording the exact sample/phase crawl handed it."""

    def __init__(self, bound: int = 4000) -> None:
        self.thresholds = SimpleNamespace(text_sample_chars=bound)
        self.calls: list[dict] = []

    def plan(self, document, **kwargs):
        self.calls.append({"document": document, **kwargs})
        if kwargs.get("phase") == "a":
            return DocumentPlan(state="defer_for_text", defer_reason="family_undetected")
        return DocumentPlan(state="abstained", abstain_reason="family_undetected_text")


def _crawler(frontier, fetcher, planner) -> Crawler:
    documents = MemoryDocuments()
    return Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=MemoryStore(),
        documents=documents,
        snapshots=MemorySnapshots(MemoryExtractions(), documents),
        adapter_factory=lambda _s: FakeAdapter([]),
        sources=[FakeSource(id="fixture")],
        planner=planner,
    )


def _summary() -> RunSummary:
    return RunSummary(run_id="probe", stage="crawl", started_at=datetime.now(UTC))


def _counting_text(monkeypatch) -> list[int]:
    """Record the byte length of every ``FetchResult.text`` decode."""
    accesses: list[int] = []
    original = FetchResult.text.fget

    def counting(self: FetchResult) -> str:
        accesses.append(len(self.body or b""))
        assert original is not None
        return original(self)

    monkeypatch.setattr(FetchResult, "text", property(counting))
    return accesses


def test_pdf_apply_never_decodes_full_body_and_plans_phase_a(monkeypatch) -> None:
    frontier = make_frontier(clock=FakeClock())
    url = "https://college.ac.in/report.pdf"
    frontier.enqueue(url)
    record = frontier.repo.get(url)
    assert record is not None
    body = b"%PDF-1.7\n" + b"x" * 200_000
    planner = CapturingPlanner()
    crawler = _crawler(
        frontier,
        FakeFetcher({url: response(url, body=body, headers={"content-type": "application/pdf"})}),
        planner,
    )
    accesses = _counting_text(monkeypatch)

    summary = _summary()
    crawler._process(record, summary=summary, source_id="fixture")

    # The whole container was never decoded as text during apply.
    assert accesses == []
    assert len(planner.calls) == 1
    assert planner.calls[0]["text_sample"] is None
    assert planner.calls[0]["phase"] == "a"
    assert summary.counts.get("stored") == 1


def test_text_apply_hands_planner_a_bounded_sample() -> None:
    frontier = make_frontier(clock=FakeClock())
    url = "https://college.ac.in/page"
    frontier.enqueue(url)
    record = frontier.repo.get(url)
    assert record is not None
    planner = CapturingPlanner(bound=4000)
    crawler = _crawler(
        frontier,
        FakeFetcher(
            {url: response(url, body=b"a" * 50_000, headers={"content-type": "text/html"})}
        ),
        planner,
    )

    crawler._process(record, summary=_summary(), source_id="fixture")

    assert len(planner.calls) == 1
    sample = planner.calls[0]["text_sample"]
    assert sample is not None and len(sample) == 4000
    assert planner.calls[0]["phase"] == "b"


def test_crawl_summary_emits_explicit_zeros_without_parks_over_cap_or_quarantine() -> None:
    # Defined counters are seeded at crawl run start: a no-park, no-over-cap,
    # no-quarantine run reports measured zeros, never absent keys that read
    # as UNKNOWN.
    frontier = make_frontier(clock=FakeClock())
    crawler = _crawler(frontier, FakeFetcher({}), CapturingPlanner())
    summary = _summary()

    crawler.drain(summary=summary, revive=False)

    assert summary.counts["admission_over_cap"] == 0
    assert summary.counts["parked_timeout"] == 0
    assert summary.counts["quarantined"] == 0


def test_pdf_planner_outcome_matches_direct_phase_a_plan() -> None:
    # The persisted outcome of a PDF apply is the planner's existing
    # phase-a (deferred) verdict for the same document, unchanged.
    frontier = make_frontier(clock=FakeClock())
    url = "https://college.ac.in/annual-report.pdf"
    frontier.enqueue(url)
    record = frontier.repo.get(url)
    assert record is not None
    body = b"%PDF-1.7\n" + b"x" * 10_000
    planner = DocumentPlanner()
    crawler = _crawler(
        frontier,
        FakeFetcher({url: response(url, body=body, headers={"content-type": "application/pdf"})}),
        planner,
    )

    crawler._process(record, summary=_summary(), source_id="fixture")

    documents = crawler.documents
    row = documents.get_by_url(url)
    assert row is not None
    direct = planner.plan(
        row,
        source=None,
        family_hint=getattr(row, "extraction_family", None),
        entity_id_hint=getattr(row, "entity_id", None),
        text_sample=None,
        role=getattr(row, "role", None),
        phase="a",
    )
    assert row.plan_state == direct.persisted_state


def test_apply_duration_recorded_in_log_and_outcome(caplog) -> None:
    frontier = make_frontier(clock=FakeClock())
    first = "https://college.ac.in/a"
    second = "https://mirror.ac.in/b"
    for url in (first, second):
        frontier.enqueue(url)
    records = {u: frontier.repo.get(u) for u in (first, second)}
    assert all(records.values())
    body = b"same page body"
    planner = CapturingPlanner()
    crawler = _crawler(
        frontier,
        FakeFetcher(
            {
                first: response(first, body=body, headers={"content-type": "text/plain"}),
                second: response(second, body=body, headers={"content-type": "text/plain"}),
            }
        ),
        planner,
    )
    summary = _summary()

    with caplog.at_level(logging.INFO, logger="fmd.orchestrate.crawl"):
        crawler._process(records[first], summary=summary, source_id="fixture")
        crawler._process(records[second], summary=summary, source_id="fixture")

    apply_lines = [r.getMessage() for r in caplog.records if "apply_ms=" in r.getMessage()]
    assert len(apply_lines) == 2
    for line in apply_lines:
        match = re.search(r"apply_ms=([0-9.]+)", line)
        assert match is not None and float(match.group(1)) >= 0
    # The deduped second fetch appended an outcome carrying the field.
    deduped = [o for o in summary.outcomes if o.get("outcome") == "deduped"]
    assert len(deduped) == 1
    assert isinstance(deduped[0].get("apply_ms"), (int, float))
    # Structured metadata covers the STORED first fetch too (it appends no
    # outcome), keyed by URL, with exact tallies — no INFO reliance.
    apply_log = summary.metadata["crawl_apply"]
    assert [e["url"] for e in apply_log] == [first, second]
    assert [e["outcome"] for e in apply_log][0] == "stored"
    assert all(isinstance(e["apply_ms"], (int, float)) and e["apply_ms"] >= 0 for e in apply_log)
    assert sum(apply_log.by_kind.values()) == 2
    assert apply_log.by_kind["stored"] == 1
    # The dedupe copy was merged AFTER timing, so it carries apply_ms too.
    dedupe_copies = [e for e in summary.metadata["dedupe"] if e.get("url") == second]
    assert len(dedupe_copies) == 1
    assert dedupe_copies[0].get("apply_ms") == deduped[0]["apply_ms"]


def test_apply_metadata_covers_failed_and_abstained_branches() -> None:
    frontier = make_frontier(clock=FakeClock())
    failed_url = "https://college.ac.in/broken"
    blocked_url = "https://college.ac.in/private"
    for url in (failed_url, blocked_url):
        frontier.enqueue(url)
    planner = CapturingPlanner()
    blocked = FetchResult(
        url=blocked_url,
        final_url=blocked_url,
        status=0,
        error="robots_disallowed",
        robots=RobotsDecision(url=blocked_url, allowed=False, reason="disallowed_by_robots"),
    )
    crawler = _crawler(
        frontier,
        FakeFetcher(
            {
                failed_url: response(
                    failed_url, status=500, body=b"boom", headers={"content-type": "text/plain"}
                ),
                blocked_url: blocked,
            }
        ),
        planner,
    )
    summary = _summary()

    crawler._process(frontier.repo.get(failed_url), summary=summary, source_id="fixture")
    crawler._process(frontier.repo.get(blocked_url), summary=summary, source_id="fixture")

    apply_log = summary.metadata["crawl_apply"]
    by_url = {e["url"]: e for e in apply_log}
    assert by_url[failed_url]["outcome"] == "failed"
    assert by_url[failed_url]["reason"] == "http_500"
    assert isinstance(by_url[failed_url]["apply_ms"], (int, float))
    assert by_url[blocked_url]["outcome"] == "abstained"
    assert by_url[blocked_url]["reason"] == "blocked_by_robots"
    assert isinstance(by_url[blocked_url]["apply_ms"], (int, float))
    # Exact counts survive bounding: one failed, one abstained.
    assert sum(apply_log.by_kind.values()) == 2
    # The appended outcomes carry the field as well.
    assert all(isinstance(o.get("apply_ms"), (int, float)) for o in summary.outcomes)
