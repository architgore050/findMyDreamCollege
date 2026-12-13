"""Post-fetch content integrity: is the body plausibly the requested resource?

A 2xx answer is not proof that the URL served what it names. Two BBAU "Office
Notice ... .pdf" URLs answered with the institution homepage HTML; the bytes
were stored as snapshots and planned as the notices, so extraction read the
wrong document. A PDF URL that returns an HTML page is a distinct, recorded
failure (``content_mismatch``), never a stored document.

The check is conservative: it only rejects a payload when the URL asks for a
specific document format (PDF/JSON/XML/CSV/office) and the body is confidently
something else. An undetectable payload is accepted and left to the extractor,
which fails honestly on unreadable bytes. Nothing here fetches: the fetch
ladder has already applied robots and politeness policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit

#: The one reason code recorded for a poisoned fetch.
CONTENT_MISMATCH = "content_mismatch"

#: URL extension -> the payload family the URL promises. An extension absent
#: here (a page, a directory, an opaque endpoint) makes no promise: a page URL
#: may legitimately serve a PDF download.
_EXPECTED_BY_SUFFIX: dict[str, str] = {
    ".pdf": "pdf",
    ".json": "json",
    ".xml": "xml",
    ".csv": "csv",
    ".xls": "office",
    ".xlsx": "office",
    ".doc": "office",
    ".docx": "office",
}

#: Content-type marker -> detected kind, consulted only after magic bytes.
_KIND_BY_CONTENT_MARKER: tuple[tuple[str, str], ...] = (
    ("pdf", "pdf"),
    ("html", "html"),
    ("xhtml", "html"),
    ("json", "json"),
    ("xml", "xml"),
    ("csv", "csv"),
    ("zip", "zip"),
    ("msword", "ole"),
    ("excel", "zip"),
    ("spreadsheet", "zip"),
)

_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


@dataclass(frozen=True)
class ContentMismatch:
    """One poisoned fetch: the URL promised ``expected``, the body is ``detected``."""

    url: str
    expected: str
    detected: str
    content_type: str | None

    def as_outcome(self, *, source_id: str | None = None) -> dict[str, Any]:
        """The run-summary outcome: reason, URL, expected/detected type."""
        entry: dict[str, Any] = {
            "url": self.url,
            "outcome": "failed",
            "reason": CONTENT_MISMATCH,
            "expected": self.expected,
            "detected": self.detected,
            "content_type": self.content_type,
        }
        if source_id:
            entry["source_id"] = source_id
        return entry


def expected_kind(url: str) -> str | None:
    """The payload family a URL's extension promises, or ``None``."""
    suffix = PurePosixPath(urlsplit(url).path).suffix.lower()
    return _EXPECTED_BY_SUFFIX.get(suffix)


def detect_payload_kind(content_type: str | None, body: bytes) -> str | None:
    """Classify *body* by magic bytes first, then by declared content-type.

    Magic bytes win over the header: a mislabelled file handler is exactly where
    the BBAU homepage hid. ``None`` means "could not tell", never "mismatch".
    """
    head = body[:2048].lstrip()
    lowered = head.lower()
    if head[:1024].lstrip()[:5] == b"%PDF-":
        return "pdf"
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if head.startswith(_OLE_MAGIC):
        return "ole"
    if (
        lowered.startswith(b"<!doctype html")
        or lowered.startswith(b"<html")
        or b"<html" in lowered[:512]
        or b"<head" in lowered[:512]
    ):
        return "html"
    if head.startswith(b"<?xml"):
        return "xml"
    if head[:1] in (b"{", b"["):
        return "json"
    marker = (content_type or "").split(";", 1)[0].strip().lower()
    for needle, kind in _KIND_BY_CONTENT_MARKER:
        if needle in marker:
            return kind
    return None


def content_mismatch(url: str, *, content_type: str | None, body: bytes) -> ContentMismatch | None:
    """The mismatch when *body* is confidently not what *url* promises.

    A PDF URL accepts only a PDF (an unreadable/unknown binary is accepted and
    fails later in extraction). For the other document formats the poisoning
    case is an HTML page -- a login/error page saved as the document. Page URLs
    never mismatch: they may serve any download.
    """
    expected = expected_kind(url)
    if expected is None:
        return None
    detected = detect_payload_kind(content_type, body)
    if detected is None or detected == expected:
        return None
    if expected == "office" and detected in {"zip", "ole"}:
        return None
    if expected != "pdf" and detected != "html":
        return None
    return ContentMismatch(
        url=url,
        expected=expected,
        detected=detected,
        content_type=content_type,
    )


__all__ = [
    "CONTENT_MISMATCH",
    "ContentMismatch",
    "content_mismatch",
    "detect_payload_kind",
    "expected_kind",
]
