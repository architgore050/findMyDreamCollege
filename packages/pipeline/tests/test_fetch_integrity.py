"""Content integrity + exact-bytes identity at store time.

The defect these tests lock down: two BBAU "Office Notice ... .pdf" URLs
answered with the institution homepage HTML (identical sha256). The bytes were
stored as if they were the PDFs and later extracted as the notices. A PDF URL
returning a page is a recorded ``content_mismatch`` with no snapshot; identical
bytes under a second URL link to the canonical document as an alias.
"""

from __future__ import annotations

from pathlib import Path

from test_orchestrate import Harness
from test_orchestrate_support import FakeAdapter, FakeFetcher, FakeSource, response

from fmd.discover.base import DocumentRef
from fmd.fetch.integrity import (
    CONTENT_MISMATCH,
    content_mismatch,
    detect_payload_kind,
    expected_kind,
)

FIXTURES = Path(__file__).parent / "fixtures" / "dedupe"
HTML = b"<!doctype html><html><head><title>BBAU</title></head><body>Home</body></html>"
PDF = FIXTURES / "annual_report_2023.pdf"


def _ref(url: str, *, source_id: str = "fixture") -> DocumentRef:
    return DocumentRef(url=url, source_id=source_id)


# ------------------------------------------------------------------ unit checks


def test_pdf_url_returning_html_is_a_mismatch() -> None:
    mismatch = content_mismatch(
        "https://bbau.ac.in/Office%20Notice/off%20note/oct26/Corrigendum.pdf",
        content_type="text/html; charset=utf-8",
        body=HTML,
    )
    assert mismatch is not None
    assert mismatch.expected == "pdf"
    assert mismatch.detected == "html"
    assert mismatch.content_type == "text/html; charset=utf-8"


def test_magic_bytes_win_over_a_lying_content_type() -> None:
    # A real PDF served as text/html is still the requested PDF.
    assert (
        content_mismatch("https://x.ac.in/a.pdf", content_type="text/html", body=PDF.read_bytes())
        is None
    )
    # An HTML body declared application/pdf is still poisoned.
    mismatch = content_mismatch("https://x.ac.in/a.pdf", content_type="application/pdf", body=HTML)
    assert mismatch is not None and mismatch.detected == "html"


def test_html_urls_and_opaque_urls_never_mismatch() -> None:
    for url in ("https://x.ac.in/index.html", "https://x.ac.in/notices/"):
        assert content_mismatch(url, content_type="text/html", body=HTML) is None
    # A download endpoint with no extension may serve anything.
    assert (
        content_mismatch(
            "https://x.ac.in/download?id=7",
            content_type="application/pdf",
            body=PDF.read_bytes(),
        )
        is None
    )
    # A .pdf URL serving an unreadable binary is accepted; extraction fails honestly.
    assert (
        content_mismatch(
            "https://x.ac.in/a.pdf", content_type="application/octet-stream", body=b"\x00\x01"
        )
        is None
    )


def test_structured_and_office_urls_reject_an_html_page() -> None:
    for url in (
        "https://x.ac.in/rows.json",
        "https://x.ac.in/rows.xml",
        "https://x.ac.in/rows.csv",
    ):
        mismatch = content_mismatch(url, content_type="text/html", body=HTML)
        assert mismatch is not None, url
    # The office formats are zip/ole containers, not HTML login pages.
    assert (
        content_mismatch("https://x.ac.in/seats.xlsx", content_type="text/html", body=HTML)
        is not None
    )
    assert (
        content_mismatch(
            "https://x.ac.in/seats.xlsx", content_type="application/zip", body=b"PK\x03\x04..."
        )
        is None
    )


def test_kind_helpers_are_explicit() -> None:
    assert expected_kind("https://x.ac.in/a.PDF?download=1") == "pdf"
    assert expected_kind("https://x.ac.in/page") is None
    assert detect_payload_kind("application/pdf", b"%PDF-1.7\n") == "pdf"
    assert detect_payload_kind("text/html", b"<html>") == "html"
    assert detect_payload_kind("application/octet-stream", b"\x00") is None


# ------------------------------------------------------------------ crawl checks


def _harness(tmp_path, registry, refs, payloads) -> Harness:
    source = FakeSource(id="fixture")
    return Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter(refs)},
        fetcher=FakeFetcher(payloads),
    )


def test_pdf_url_returning_html_is_not_stored_as_the_document(tmp_path, registry) -> None:
    url = "https://bbau.ac.in/Office Notice/off note/oct26/Corrigendum.pdf"
    harness = _harness(
        tmp_path,
        registry,
        [_ref(url)],
        {url: response(url, body=HTML, headers={"content-type": "text/html; charset=utf-8"})},
    )

    # One ref per run: the mismatch is retried later by the frontier, not in-run.
    summary = harness.orchestrator.crawl(limit=1)

    assert summary.counts[CONTENT_MISMATCH] == 1
    assert summary.counts.get("stored", 0) == 0
    assert summary.counts.get("fetched", 0) == 0
    assert harness.snapshots.rows == []
    assert harness.documents.get_by_url(url) is None
    entry = next(o for o in summary.outcomes if o.get("reason") == CONTENT_MISMATCH)
    assert entry["url"] == url
    assert entry["expected"] == "pdf"
    assert entry["detected"] == "html"
    assert entry["content_type"].startswith("text/html")
    assert any(f.get("reason") == CONTENT_MISMATCH for f in summary.failures)


def test_html_page_is_stored_normally(tmp_path, registry) -> None:
    url = "https://college.ac.in/notices/index.html"
    harness = _harness(
        tmp_path,
        registry,
        [_ref(url)],
        {url: response(url, body=HTML, headers={"content-type": "text/html"})},
    )

    summary = harness.orchestrator.crawl(limit=10)

    assert summary.counts["stored"] == 1
    assert summary.counts.get(CONTENT_MISMATCH, 0) == 0
    assert len(harness.snapshots.rows) == 1


def test_identical_bytes_under_two_urls_are_one_canonical_and_an_alias(tmp_path, registry) -> None:
    first = "https://alpha.ac.in/notice.pdf"
    second = "https://beta.ac.in/notice-mirror.pdf"
    body = PDF.read_bytes()
    source = FakeSource(id="fixture")
    adapter = FakeAdapter([_ref(first)])
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: adapter},
        fetcher=FakeFetcher(
            {
                first: response(first, body=body, headers={"content-type": "application/pdf"}),
                second: response(second, body=body, headers={"content-type": "application/pdf"}),
            }
        ),
    )

    harness.orchestrator.crawl(limit=10)
    # A new run: the in-memory owner map is gone; the snapshot store must answer.
    adapter.refs = [_ref(second)]
    summary = harness.orchestrator.crawl(limit=10)

    assert summary.counts["deduped"] == 1
    assert len(harness.snapshots.rows) == 1
    canonical = harness.documents.get_by_url(first)
    alias = harness.documents.get_by_url(second)
    assert canonical is not None and alias is not None
    assert alias.dedupe_reason == "duplicate_sha256"
    assert alias.dedupe_compared_document_id == canonical.id
    assert alias.plan_state == "not_applicable"
    assert (alias.plan_reason or "").startswith(f"duplicate_of:{canonical.id}")
    entry = summary.metadata["dedupe"][0]
    assert entry["reason"] == "duplicate_sha256"
    assert entry["compared_document_id"] == canonical.id
    assert entry["compared_url"] == first
