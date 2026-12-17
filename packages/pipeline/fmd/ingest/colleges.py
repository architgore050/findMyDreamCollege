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
  becomes an entity with ``website=None`` and no crawl seed;
* a college type is read only from an explicit word in the printed name
  (``DENTAL COLLEGE``, ``COLLEGE OF NURSING``) through the registry's ordered
  ``type_patterns``; a name with no type word stays ``UNKNOWN`` (``None``), never
  inferred from the university or the courses it might offer;
* the state is the source's own state context (the affiliating university is
  in one state and affiliation is state-scoped), read from
  ``params.per_domain.<host>.state`` metadata, never parsed out of a name.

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


def college_type(name: str, type_patterns: Mapping[str, str]) -> str | None:
    """The registry's first type whose pattern appears in ``name``, or ``None``.

    ``type_patterns`` is ordered (YAML mapping order): the most specific type
    is declared first. A name that prints no type word matches nothing and is
    ``UNKNOWN`` - the caller never falls back to a default type.
    """
    for label, pattern in type_patterns.items():
        if re.search(str(pattern), name):
            return str(label)
    return None


def per_domain_state(params: Mapping[str, Any], url: str) -> str | None:
    """The state the source declares for a document's host, or ``None``.

    ``params.per_domain.<host>.state`` is metadata about the institution that
    publishes the document (RUHS is in Rajasthan), the same per-domain block the
    adapter reads for fetch settings. Affiliation is state-scoped, so a college
    list published by that university describes colleges in that state. The
    state is never read out of a college name: a name may carry a city, not a
    state, and a guess would stamp a wrong state on an entity.
    """
    per_domain = params.get("per_domain") or {}
    if not isinstance(per_domain, Mapping):
        return None
    host = (urlsplit(url).hostname or "").lower()
    for key, entry in per_domain.items():
        if not isinstance(entry, Mapping):
            continue
        domain = str(key).lower().lstrip(".")
        if not domain or not host_matches(host, domain):
            continue
        state = entry.get("state")
        if state:
            return str(state)
    return None


def college_records_from_html(
    text: str,
    *,
    college_pattern: str,
    base_url: str,
    placeholder_pattern: str = DEFAULT_PLACEHOLDER_PATTERN,
    type_patterns: Mapping[str, str] | None = None,
    state: str | None = None,
) -> tuple[list[InventoryRecord], list[dict[str, Any]]]:
    """Parse one college-list page into ``(kept, dropped)`` records.

    ``kept`` is ordered by first appearance and deduplicated by case-folded
    name. ``dropped`` records a reason per refused label (``placeholder`` or
    ``duplicate``) and per ignored link (``in_site``: a navigation link back
    into the university, ``non_http``), so a run ledger can say why a page
    named fewer colleges than it printed.

    ``type_patterns`` (registry ``college_list.type_patterns``) maps a college
    type to an explicit pattern; ``state`` is the source's own state context.
    Both are optional: without them the record keeps ``UNKNOWN`` fields.
    """
    parser = _CollegeListParser()
    parser.feed(text)
    parser.close()
    parser.finish()

    college_re = re.compile(college_pattern)
    placeholder_re = re.compile(placeholder_pattern)
    type_patterns = type_patterns or {}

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
        kept.append(
            InventoryRecord(
                name=label,
                website=websites.get(key),
                institution_type=college_type(label, type_patterns),
                state=state,
            )
        )
    return kept, dropped


def college_list_config(params: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The registry's ``params.college_list`` block, when one is declared."""
    block = params.get("college_list")
    return block if isinstance(block, Mapping) else None


__all__ = [
    "DEFAULT_PLACEHOLDER_PATTERN",
    "college_list_config",
    "college_records_from_html",
    "college_type",
    "per_domain_state",
    "same_site",
]
