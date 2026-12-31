"""Text acquisition and provenance-preserving extraction tiers (brief §9).

The acquisition layer is deliberately separate from LLM extraction:

* :mod:`fmd.acquire.canonical` builds **one canonical string per page** from
  geometry-bearing blocks and keeps a lossless character map back to
  ``(page_no, bbox, pdfium_char_idx)``. Quotes are resolved by
  :mod:`fmd.extract.validate` against this text; bboxes are derived from the
  resolved offsets, never guessed.
* :mod:`fmd.acquire.tiers` chooses and runs T0 (pdftext), T1 (Docling),
  T2 (the configured OCR backend: rapidocr | qwen3vl | paddleocr) and T3
  (human queue). There is no second OCR tier: a failed T2 engine parks.
* :mod:`fmd.acquire.guards` flags repetition loops and entropy collapse so an
  OCR hallucination can never reach claim extraction.
* :mod:`fmd.acquire.tables` records ``(row, col, header_text)`` for numeric
  table cells and marks ambiguous header associations.

Every threshold and backend name is read from ``config/acquire.yaml`` through
the registry; nothing here hardcodes a model, a limit or an institution.
"""

from fmd.acquire.canonical import (
    BBox,
    CanonicalText,
    CharAnchor,
    PageGeometry,
    SpanHit,
    TextBlock,
    build_canonical,
)
from fmd.acquire.errors import ArtifactsUnavailable, TierUnavailable
from fmd.acquire.guards import (
    AnomalyReport,
    BlockAnomaly,
    GuardTrip,
    born_digital_length_warnings,
    detect_anomalies,
    guard_trip_summary,
    repeated_substring_ratio,
)
from fmd.acquire.legacy_font import (
    LegacyIndicEvidence,
    detect_legacy_font_indic,
    legacy_indic_evidence,
)
from fmd.acquire.legacy_font_probe import (
    LEGACY_FONT_ONLY,
    MIXED,
    NO_TEXT_LAYER,
    UNICODE_TEXT_LAYER,
    LegacyFontProbe,
    probe_legacy_fonts,
)
from fmd.acquire.outline import (
    OutlineNode,
    OutlinePolicy,
    SectionIndex,
    breadcrumb_of,
    build_outline,
    outline_summary,
)
from fmd.acquire.tables import CellHeaderLink, TableCellAssociation, associate_headers
from fmd.acquire.tiers import (
    LEGACY_FONT_UNDECODABLE,
    AcquirePolicy,
    TierDecision,
    apply_anomaly_guard,
    docling_artifacts_path,
    indic_self_check,
    offline_enabled,
    plan_tiers,
    probe,
    run_tiers,
    select_tier,
    t0_extract,
    t1_extract,
    t2_extract,
)
from fmd.acquire.types import ExtractedDoc, PageSpan, ScanProfile, Table

__all__ = [
    "AcquirePolicy",
    "AnomalyReport",
    "ArtifactsUnavailable",
    "BBox",
    "BlockAnomaly",
    "CanonicalText",
    "CellHeaderLink",
    "CharAnchor",
    "ExtractedDoc",
    "GuardTrip",
    "LegacyIndicEvidence",
    "LegacyFontProbe",
    "LEGACY_FONT_UNDECODABLE",
    "LEGACY_FONT_ONLY",
    "MIXED",
    "NO_TEXT_LAYER",
    "UNICODE_TEXT_LAYER",
    "PageGeometry",
    "PageSpan",
    "ScanProfile",
    "SpanHit",
    "Table",
    "TableCellAssociation",
    "TextBlock",
    "TierDecision",
    "TierUnavailable",
    "OutlineNode",
    "OutlinePolicy",
    "SectionIndex",
    "apply_anomaly_guard",
    "associate_headers",
    "born_digital_length_warnings",
    "breadcrumb_of",
    "build_canonical",
    "build_outline",
    "detect_anomalies",
    "detect_legacy_font_indic",
    "docling_artifacts_path",
    "guard_trip_summary",
    "indic_self_check",
    "legacy_indic_evidence",
    "offline_enabled",
    "outline_summary",
    "plan_tiers",
    "probe",
    "probe_legacy_fonts",
    "repeated_substring_ratio",
    "run_tiers",
    "select_tier",
    "t0_extract",
    "t1_extract",
    "t2_extract",
]
