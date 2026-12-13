"""Bounded text extraction from a fetch result.

The gap-fill agent reads pages, it does not parse evidence: HTML is reduced to
visible text, plain text/XML/JSON pass through, and a PDF is read through the
existing T0 text layer (``pdftext``, the approved CPU utility) so the planner
can read a fetched PDF instead of retrying it as a dead end. Anything truly
binary (DOCX, ZIP, ...) is reported as an unsupported content type instead of
being decoded into garbage. No OCR, no Docling - an unreadable PDF candidate is
still a valid frontier append, the normal acquire stage owns converting it.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

from fmd.fetch.types import FetchResult

_SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "head"})
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "td",
        "th",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "section",
        "article",
        "header",
        "footer",
        "table",
        "ul",
        "ol",
    }
)


class _VisibleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _VisibleText()
    parser.feed(html)
    parser.close()
    return normalise_text("".join(parser.parts))


def normalise_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def text_from_fetch_result(result: FetchResult) -> tuple[str, str | None]:
    """Visible text of one fetch. Returns ``(text, note)``.

    ``note`` explains an empty/unreadable page and is recorded on the visit; it
    is never a substitute for the HTTP status the planner also sees. The text is
    not truncated here: the agent keeps only a bounded window around the field
    token in the artifact, while the whole page can be inspected for it.
    """
    if not result.ok:
        return "", result.error or f"http_{result.status}"
    headers = {str(key).lower(): value for key, value in result.headers.items()}
    content_type = (headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if content_type in {"application/pdf", "application/octet-stream"} or content_type.endswith(
        ("/pdf", "/zip", "/msword", "/vnd.openxmlformats-officedocument.wordprocessingml.document")
    ):
        if (
            content_type == "application/pdf"
            or content_type.endswith("/pdf")
            or _looks_pdf(result.body)
        ):
            return _pdf_text(result.body)
        return "", f"unsupported_content_type:{content_type or 'unknown'}"
    raw = result.text
    if content_type in {"text/html", "application/xhtml+xml"} or (
        not content_type and "<html" in raw[:2000].lower()
    ):
        return html_to_text(raw), None
    if content_type.startswith("text/") or content_type in {
        "application/json",
        "application/xml",
    }:
        return normalise_text(raw), None
    return "", f"unsupported_content_type:{content_type or 'unknown'}"


def _looks_pdf(data: bytes) -> bool:
    return data.lstrip()[:5] == b"%PDF-"


def _pdf_text(data: bytes) -> tuple[str, str | None]:
    """Read a fetched PDF through the T0 text layer (``pdftext``).

    This is the approved CPU utility (``docs/.../decisions/cpu-exceptions.md``
    row 1), not a new engine: the same text layer acquisition uses. A PDF
    without a text layer (or with pdftext unavailable) is recorded as
    unreadable so the agent forbids retrying it; OCR stays the acquire stage's
    job.
    """
    from fmd.acquire.errors import TierUnavailable
    from fmd.acquire.tiers import t0_extract

    try:
        doc = t0_extract(data)
    except TierUnavailable as exc:
        return "", f"pdf_text_unavailable:{exc}"
    text = normalise_text(doc.text)
    if not text:
        return "", "pdf_text_unavailable:empty_text_layer"
    return text, None


__all__ = ["html_to_text", "normalise_text", "text_from_fetch_result"]
