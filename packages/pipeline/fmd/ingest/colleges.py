"""Affiliated-college lists -> institution records (pure, offline).

A state health-science university publishes the colleges it affiliates as an
HTML page: a ``<select>`` of names (RUHS), a table of links (TNMGRMU), or a
seat-matrix page naming the colleges. That page is *inventory*, not evidence:
it names institutions, so it belongs in the entity graph and the institution
crawl queue, never in the extractor.

This module reads only the page's structure:

* every ``<option>`` label and every *off-host* anchor label matching the
  registry's college pattern becomes one institution record;
* a college website is taken from an anchor href **only** when the link points
  off the university's own host - a link back into the university site is not a
  college domain and must not collapse every college onto one queue row (it is
  also not a college name: "Affiliated Colleges" is navigation);
* no domain is ever invented from a name. A college without a published link
  becomes an entity with ``website=None`` and no crawl seed.

Names are whitespace-collapsed and deduplicated case-insensitively; the first
spelling seen wins. The parser never invents a college and never reads text as
a name: only option/anchor labels are considered.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

from fmd.domains import host_matches, normalise_host
from fmd.ingest.inventory import InventoryRecord

#: Option labels that are UI chrome, not colleges. A registry may override it.
DEFAULT_PLACEHOLDER_PATTERN = r"(?i)^(select|choose|all|--)\b"


class _CollegeListParser(HTMLParser):
    """Collect ``<option>`` labels and ``<a href>`` anchors without a DOM."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.options: list[str] = []
        self.anchors: list[tuple[str, str]] = []
        self._option_text: list[str] | None = None
        self._anchor_href: str | None = None
        self._anchor_text: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        name = tag.lower()
        if name in {"option", "a"}:
            # Browsers close an unclosed <option>/<a> when the next one starts;
            # many real pages rely on that and would otherwise lose every
            # entry but the last one.
            self._flush_option()
            self._flush_anchor()
        if name == "option":
            self._option_text = []
        elif name == "a":
            self._anchor_href = dict(attrs).get("href")
            self._anchor_text = []

    def handle_data(self, data: str) -> None:
        if self._option_text is not None:
            self._option_text.append(data)
        if self._anchor_href is not None:
            self._anchor_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        name = tag.lower()
        if name == "option":
            self._flush_option()
        elif name == "a":
            self._flush_anchor()

    def _flush_option(self) -> None:
        if self._option_text is None:
            return
        label = " ".join("".join(self._option_text).split())
        if label:
            self.options.append(label)
        self._option_text = None

    def _flush_anchor(self) -> None:
        if self._anchor_href is None:
            return
        label = " ".join("".join(self._anchor_text).split())
        self.anchors.append((self._anchor_href, label))
        self._anchor_href = None
        self._anchor_text = []

    def finish(self) -> None:
        """Flush an entry left open by a page that never closes its tags."""
        self._flush_option()
        self._flush_anchor()


def _host(url: str) -> str:
    return normalise_host(urlsplit(url).hostname)


def same_site(base_url: str, other_url: str) -> bool:
    """Whether ``other_url`` is the base host or one of its subdomains."""
    return host_matches(_host(other_url), _host(base_url))


def college_records_from_html(
    text: str,
    *,
    college_pattern: str,
    base_url: str,
    placeholder_pattern: str = DEFAULT_PLACEHOLDER_PATTERN,
) -> tuple[list[InventoryRecord], list[dict[str, Any]]]:
    """Parse one college-list page into ``(kept, dropped)`` records.

    ``kept`` is ordered by first appearance and deduplicated by case-folded
    name. ``dropped`` records a reason per refused label (``placeholder`` or
    ``duplicate``) and per ignored link (``in_site``: a navigation link back
    into the university, ``non_http``), so a run ledger can say why a page
    named fewer colleges than it printed.
    """
    parser = _CollegeListParser()
    parser.feed(text)
    parser.close()
    parser.finish()

    college_re = re.compile(college_pattern)
    placeholder_re = re.compile(placeholder_pattern)

    websites: dict[str, str] = {}
    linked: list[str] = []
    ignored: list[dict[str, Any]] = []
    seen_ignored: set[tuple[str, str]] = set()
    for href, label in parser.anchors:
        if not href or not label or not college_re.search(label):
            continue
        url = urljoin(base_url, href)
        if urlsplit(url).scheme not in {"http", "https"}:
            reason = "non_http"
        elif same_site(base_url, url):
            # The university's own page, not the college's site: an in-site
            # "Affiliated Colleges" nav link is not a college. It is recorded
            # (once per URL) so a page that names no college explains why
            # instead of parsing to a silent zero.
            reason = "in_site"
        else:
            websites.setdefault(label.casefold(), url)
            linked.append(label)
            continue
        key = (reason, url)
        if key not in seen_ignored:
            seen_ignored.add(key)
            ignored.append({"reason": reason, "name": label, "href": url})

    kept: list[InventoryRecord] = []
    dropped: list[dict[str, Any]] = list(ignored)
    seen: set[str] = set()
    labels = list(parser.options) + linked
    for label in labels:
        if not label or not college_re.search(label):
            continue
        key = label.casefold()
        if placeholder_re.search(label):
            dropped.append({"reason": "placeholder", "name": label})
            continue
        if key in seen:
            dropped.append({"reason": "duplicate", "name": label})
            continue
        seen.add(key)
        kept.append(InventoryRecord(name=label, website=websites.get(key)))
    return kept, dropped


def college_list_config(params: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The registry's ``params.college_list`` block, when one is declared."""
    block = params.get("college_list")
    return block if isinstance(block, Mapping) else None


__all__ = [
    "DEFAULT_PLACEHOLDER_PATTERN",
    "college_list_config",
    "college_records_from_html",
    "same_site",
]
