"""NAAC accreditation-results listing (spec §4.3.1).

One Joomla page links ~1,539 PDFs. ``http://`` times out; only ``https://`` works
and the certificate chain is incomplete, which is a fetch-layer trust problem
(fixed by the per-host CA bundle in ``config/acquire.yaml``), not an adapter
one. Filenames are irregular, so classification is by anchor text/table context;
the adapter resolves the links, ranks them, and caps one run's intake.

Ranking is registry data (``params``):

* ``link_text_pattern`` marks the preferred anchors (Health Sciences and the
  cycle/CGPA rows). Preferred refs sort ahead of everything else.
* ``sc_number_pattern`` reads the Standing-Committee number from the href
  (``258SC``, ``SC_258``, ``63-SC``): a higher SC is a newer result and sorts
  first within a band.
* ``backfill`` appends the remaining AccreditationResults anchors after the
  preferred ones instead of dropping them: the full listing is a budgeted
  backfill, and only ``max_documents`` bounds one run.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from fmd.adapters.base import BaseAdapter, SourceUnavailable, anchors, matches, resolve
from fmd.discover.base import DocumentRef

#: Priority bands. A Health Sciences list (the medical institutions) outranks
#: every other preferred row even at a lower SC number; within a band the newer
#: Standing Committee wins. Backfill stays positive but below both.
PRIMARY_PRIORITY = 2000
PREFERRED_PRIORITY = 1000
BACKFILL_PRIORITY = 0

DEFAULT_SC_NUMBER_PATTERN = r"(?i)(?:(\d{1,3})\s*(?:st|nd|rd|th)?\s*[-_ ]?SC\b|SC[-_ ]?(\d{1,3})\b)"


class NaacAdapter(BaseAdapter):
    name = "naac"

    def _sc_number(self, href: str) -> int | None:
        pattern = self.param("sc_number_pattern", DEFAULT_SC_NUMBER_PATTERN)
        match = re.search(pattern, href or "")
        if match is None:
            return None
        for group in match.groups():
            if group:
                return int(group)
        return None

    def parse_listing(self, text: str) -> list[DocumentRef]:
        base = self.param("listing_url") or getattr(self.source, "base_url", "")
        href_pattern = self.param("pdf_href_pattern", r"\.pdf$")
        text_pattern = self.param("link_text_pattern")
        prefer_pattern = self.param("prefer_anchor_pattern", text_pattern)
        primary_pattern = self.param("primary_anchor_pattern")
        # Hard exclusion before preference/backfill: a Teacher-Education list is
        # another school's accreditation and must never be attributed to a
        # medical institution.
        exclude_pattern = self.param("exclude_anchor_pattern")
        backfill = bool(self.param("backfill", True))
        try:
            max_documents = max(0, int(self.param("max_documents", 0) or 0))
        except (TypeError, ValueError):
            max_documents = 0

        preferred: list[tuple[int | None, DocumentRef]] = []
        rest: list[tuple[int | None, DocumentRef]] = []
        seen: set[str] = set()
        for href, label in anchors(text):
            if not href or not matches(href_pattern, href):
                continue
            if matches(exclude_pattern, label):
                continue
            url = resolve(base, href)
            if url in seen:
                continue
            seen.add(url)
            sc_number = self._sc_number(href)
            is_preferred = matches(prefer_pattern, label)
            if not is_preferred and not backfill:
                continue
            is_primary = is_preferred and matches(primary_pattern, label)
            band = (
                PRIMARY_PRIORITY
                if is_primary
                else (PREFERRED_PRIORITY if is_preferred else BACKFILL_PRIORITY)
            )
            ref = self.ref(
                url,
                metadata={
                    "anchor_text": label,
                    "sc_number": sc_number,
                    "naac_preferred": is_preferred,
                    "naac_primary": is_primary,
                },
                priority=band + (sc_number or 0),
            )
            (preferred if is_preferred else rest).append((sc_number, ref))

        def newest_first(
            items: list[tuple[int | None, DocumentRef]],
        ) -> list[tuple[int | None, DocumentRef]]:
            # Sort by the full priority (band + SC), not SC alone: a Health
            # Sciences list at SC 258 must outrank a CGPA-change row at 265.
            # Stable, so equal priorities keep their printed order.
            return sorted(items, key=lambda item: -item[1].priority)

        ordered = [ref for _, ref in newest_first(preferred)]
        ordered += [ref for _, ref in newest_first(rest)]
        if max_documents:
            ordered = ordered[:max_documents]
        return ordered

    def fetch(self) -> Iterable[DocumentRef]:
        url = self.param("listing_url") or getattr(self.source, "base_url", None)
        if not url:
            raise SourceUnavailable("no_listing_url", detail="naac has no listing URL")
        return self.parse_listing(self.fetch_text(url))
