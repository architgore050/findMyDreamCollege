"""Document records shared by the acquisition tiers.

``ExtractedDoc`` is the single object the extraction pipeline consumes. It
carries the canonical text, the page geometry needed to validate bboxes, the
blocks the text was built from, the anomaly verdict and the table cell
associations. Everything except the anchors is JSON-serialisable through
:meth:`ExtractedDoc.to_structure`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from fmd.acquire.canonical import (
    CanonicalText,
    PageGeometry,
    TextBlock,
)
from fmd.acquire.guards import GuardTrip

Granularity = Literal["glyph", "span", "block"]


@dataclass(frozen=True)
class PageSpan:
    page: int
    char_start: int
    char_end: int

    def as_dict(self) -> dict[str, int]:
        return {"page": self.page, "char_start": self.char_start, "char_end": self.char_end}


@dataclass(frozen=True)
class Table:
    rows: list[list[str]]
    page: int | None = None
    caption: str | None = None
    #: The numeric cell → column-header links (``CellHeaderLink``), as built by
    #: ``associate_headers``; ``None``/absent for OCR tables without headers.
    cells: tuple[Any, ...] = ()
    column_header_uncertain: bool = False
    confidence: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "page": self.page,
            "caption": self.caption,
            "column_header_uncertain": self.column_header_uncertain,
            "confidence": self.confidence,
            "cells": [cell.as_dict() for cell in self.cells],
        }


@dataclass(frozen=True)
class ScanProfile:
    page_count: int
    char_count: int
    chars_per_page: float
    #: Devanagari codepoints and their share of script letters. Routing needs
    #: both a floor (a stray glyph is not Hindi) and a share (39 glyphs in an
    #: English report are not a Hindi document).
    devanagari_chars: int
    devanagari_share: float
    tables_detected: bool
    two_column: bool = False
    table_confidence: float | None = None
    image_only: bool = False
    #: The text layer looks like legacy-font Hindi (Kruti Dev / Chanakya):
    #: Latin mojibake with Indic structure, no Devanagari codepoints. It is a
    #: routing signal, never a decode.
    legacy_indic: bool = False
    #: Pages with no text layer at all (zero stripped characters) while the
    #: document as a whole may still carry text elsewhere. Per-page image-only
    #: detection: a mixed born-digital/scan PDF must never silently drop its
    #: scanned pages behind a healthy whole-document mean.
    image_only_pages: tuple[int, ...] = ()


@dataclass(frozen=True)
class ExtractedDoc:
    """Canonical text plus everything needed to audit where it came from."""

    text: str
    page_map: list[PageSpan]
    tables: list[Table]
    tier: str
    tool: str
    tool_version: str | None = None
    fallback_from: str | None = None
    notes: tuple[str, ...] = ()
    canonical: CanonicalText | None = None
    pages: tuple[PageGeometry, ...] = ()
    blocks: tuple[TextBlock, ...] = ()
    bbox_granularity: Granularity = "span"
    ocr_anomaly: bool = False
    anomaly_reasons: tuple[str, ...] = ()
    anomalous_pages: tuple[int, ...] = ()
    guard_trips: tuple[GuardTrip, ...] = ()
    needs_review: bool = False
    #: Stable code for a review routed to T3 for a non-model reason (e.g.
    #: ``artifacts_unavailable_offline``). Anomaly reasons stay separate.
    review_reason: str | None = None
    #: The text layer carried a legacy-font Indic fingerprint (Kruti Dev /
    #: Chanakya): non-Unicode Hindi mojibake. Recorded on the parse so the
    #: routing decision and an undecodable transcript stay auditable.
    legacy_font_indic: bool = False
    #: Pre-OCR font/encoding probe verdict (``legacy_font_only``, ``mixed``,
    #: ``unicode_text_layer``, ``no_text_layer``) with its measured numbers.
    #: Transient on purpose: it describes the probe over the source bytes, not
    #: the parse, so it is not part of the cached payload; a cached parse is
    #: reconstructed without it and the run summary aggregates it at conversion
    #: time (``legacy_font_probe:<verdict>``, pages saved).
    legacy_font_probe: dict[str, Any] | None = None
    #: Human-readable detail for ``review_reason``: the measured value and why
    #: the configured fallback could not run (e.g. the Indic self-check ratio
    #: and the missing endpoint). Persisted with the T3 record, never lost.
    review_detail: str | None = None
    two_column: bool = False
    table_confidence: float | None = None
    #: OCR engine provenance (engine, engine_version, model_ids, device,
    #: per-page confidence/flags). ``None`` for born-digital tiers (T0/T1),
    #: a flat JSON-serialisable dict for OCR tiers — every scanned page
    #: records what read it, so a mixed-engine corpus stays reproducible.
    engine_meta: dict[str, Any] | None = None
    #: Pages that arrived with no text layer (suspected image-only pages),
    #: stamped by the tier dispatcher from the producer-side probe. Carried
    #: through the parse cache so a document that needed OCR for some pages
    #: (or parked because OCR was unavailable) never replays as if every
    #: page had a born-digital text layer. Empty for single-shape documents.
    image_only_pages: tuple[int, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def is_refused(self) -> bool:
        """The parse is a refusal (T3/human queue, OCR anomaly or empty text).

        Exactly the shapes the parse cache refuses to store: an incomplete or
        refused parse is never evidence, so no retry can turn it into a cached
        parse. It must be parked, not settled as a success.
        """
        return bool(self.ocr_anomaly or self.needs_review or self.is_empty)

    def review_reasons(self) -> list[str]:
        """Every stable reason this parse went to the human queue, de-duplicated.

        ``review_reason`` (a non-model T3 cause) comes first, then the anomaly
        reasons, then ``empty_text``: a document can carry more than one, and
        the specific reason is what makes the queue actionable.
        """
        reasons: list[str] = []
        if self.review_reason:
            reasons.append(self.review_reason)
        reasons.extend(self.anomaly_reasons)
        if self.is_empty:
            reasons.append("empty_text")
        return list(dict.fromkeys(reasons)) or ["tier_escalation"]

    def review_notes(self) -> str | None:
        """Human-readable detail for the review record (measured values, why)."""
        if self.review_detail:
            return self.review_detail
        if self.notes:
            return "; ".join(self.notes)
        return None

    def guard_trips_by_name(self) -> dict[str, int]:
        """Guard refusals counted by name for the run summary."""
        counts: dict[str, int] = {}
        for trip in self.guard_trips:
            counts[trip.guard] = counts.get(trip.guard, 0) + 1
        return dict(sorted(counts.items()))

    def page_box(self, page_no: int) -> tuple[float, float, float, float] | None:
        for page in self.pages:
            if page.page_no == page_no:
                return page.bbox
        return None

    def bboxes_for_offsets(self, start: int, end: int) -> list[dict[str, Any]]:
        if self.canonical is None:
            return []
        return [hit.as_dict() for hit in self.canonical.bboxes(start, end)]

    def to_structure(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "tool": self.tool,
            "tool_version": self.tool_version,
            "fallback_from": self.fallback_from,
            "notes": list(self.notes),
            "page_map": [span.as_dict() for span in self.page_map],
            "tables": [table.as_dict() for table in self.tables],
            "bbox_granularity": self.bbox_granularity,
            "pages": [
                {
                    **page.as_dict(),
                    "ocr_anomaly": page.page_no in self.anomalous_pages,
                }
                for page in self.pages
            ],
            "ocr_anomaly": self.ocr_anomaly,
            "anomaly_reasons": list(self.anomaly_reasons),
            "anomalous_pages": list(self.anomalous_pages),
            "guard_trips": [trip.as_dict() for trip in self.guard_trips],
            "guard_trips_by_name": self.guard_trips_by_name(),
            "needs_review": self.needs_review,
            "review_reason": self.review_reason,
            "review_detail": self.review_detail,
            "legacy_font_indic": self.legacy_font_indic,
            "image_only_pages": list(self.image_only_pages),
            "two_column": self.two_column,
            "table_confidence": self.table_confidence,
            "engine_meta": self.engine_meta,
            "table_cells_uncertain": any(table.column_header_uncertain for table in self.tables),
            "block_count": len(self.blocks),
        }

    def as_review_item(self) -> dict[str, Any]:
        return {
            "tier": "T3",
            "tool": "human_queue",
            "reasons": self.review_reasons(),
            "review_detail": self.review_notes(),
            "notes": list(self.notes),
            "guard_trips": [trip.as_dict() for trip in self.guard_trips],
            "guard_trips_by_name": self.guard_trips_by_name(),
            "anomalous_pages": list(self.anomalous_pages),
            "page_count": len(self.pages or self.page_map),
            "table_confidence": self.table_confidence,
            "engine_meta": self.engine_meta,
            "legacy_font_indic": self.legacy_font_indic,
            "image_only_pages": list(self.image_only_pages),
            "legacy_font_probe": self.legacy_font_probe,
        }


def page_spans(pages: tuple[PageGeometry, ...]) -> list[PageSpan]:
    return [
        PageSpan(page=page.page_no, char_start=page.char_start, char_end=page.char_end)
        for page in pages
    ]


__all__ = [
    "ExtractedDoc",
    "Granularity",
    "PageSpan",
    "ScanProfile",
    "Table",
    "page_spans",
]
