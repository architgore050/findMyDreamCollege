"""Tier orchestration: cheapest tier that can actually read the document.

Order (all thresholds in ``config/acquire.yaml``):

1. T0 pdftext. Text layer present and ``text_min_chars_per_page`` met, no
   tables/two-column layout, Latin script → T0 is enough.
2. Tables / two-column layout → T1 Docling (layout + table structure).
3. Image-only pages, a T1 table-confidence below the configured floor,
   Devanagari text, or legacy-font Hindi (Kruti Dev / Chanakya: Latin mojibake
   with Indic structure and no Devanagari codepoints) → T2 OCR.
   ``backends.T2.backend`` selects the engine: ``rapidocr`` (in-process PP-OCR
   via the RapidOCR runner, default on this host), ``qwen3vl`` (vLLM endpoint)
   or ``paddleocr`` (alternate engine).
4. T2's Indic self-check fails → T3 human queue with the measured ratio —
   never a silent mojibake transcript and never an automatic second-engine
   run (invariant 12): ``backends.T2.backend`` is the single configured
   reader for the document's shape; running another engine is an operator
   config change, not a runtime switch.
5. Repetition-loop / entropy / length anomaly **in OCR output** → T3 human
   queue, never claims. T0/T1 output is never refused on length: a born-digital
   table is evidence, and the page-median rule is a log diagnostic there.
6. Legacy-font Hindi that no tier could decode (still the same fingerprint, or
   an empty transcript) → T3 with ``legacy_font_undecodable``; the fingerprint
   is recorded on the parse either way.

Heavy dependencies are imported inside the tier functions. A base install
imports this module and runs T0; T1/T2 raise :class:`TierUnavailable` with
the exact fix. CI runs T0 plus injected fakes only.

Budget aborts (the single per-document time budget, checked up front against
the page count) and device failures raise :class:`AcquisitionFailed` with
stable ``acquisition_failed:`` reasons and are **never** converted into a
cheaper-tier fallback: an aborted OCR publishes no partial claims (D18).
"""

from __future__ import annotations

import base64
import importlib
import importlib.metadata
import logging
import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import httpx
import yaml

from fmd.acquire.canonical import PageGeometry, TextBlock, build_canonical
from fmd.acquire.errors import (
    ACQUISITION_FAILED_PREFIX,
    AcquisitionFailed,
    ArtifactsUnavailable,
    TierUnavailable,
)
from fmd.acquire.guards import (
    OCR_TIERS,
    AnomalyReport,
    PageEvidence,
    born_digital_length_warnings,
    detect_anomalies,
)
from fmd.acquire.legacy_font import detect_legacy_font_indic, legacy_indic_evidence
from fmd.acquire.legacy_font_probe import (
    UNICODE_TEXT_LAYER,
    LegacyFontProbe,
    probe_legacy_fonts,
    slice_pdf_pages,
)
from fmd.acquire.outline import OutlinePolicy
from fmd.acquire.rapidocr_backend import (
    RapidOCRBackend,
    RapidOCRSettings,
)
from fmd.acquire.tables import associate_headers, table_confidence
from fmd.acquire.types import (
    ExtractedDoc,
    PageSpan,
    ScanProfile,
    Table,
)

TIERS_YAML = Path(__file__).resolve().parents[1] / "extract" / "tiers.yaml"
TIER_ORDER = ("T0", "T1", "T2", "T3")
_DEVANAGARI = range(0x0900, 0x0980)
#: Stable review reason (never prose): offline mode has no Docling artifacts.
ARTIFACTS_UNAVAILABLE_OFFLINE = "artifacts_unavailable_offline"
#: Stable review reason: OCR could not run and the source is a scan, so the
#: whitespace "text layer" is not evidence (never send it to the LLM).
OCR_UNAVAILABLE_SPARSE_SCAN = "ocr_unavailable_sparse_scan"
#: Stable review reason: the tier this document needed is unavailable (not
#: installed, no endpoint, service down). The document is parked for review
#: and is NEVER silently downgraded to the flat T0 text layer (invariant 12):
#: T0 cannot answer a layout/table/OCR question, so its text is not a
#: substitute parse. The detail carries the tier and the underlying error.
TIER_UNAVAILABLE = "tier_unavailable"
#: Stable review reason: T2's Indic self-check failed on Devanagari-bearing
#: output. Nothing re-runs the document through a second OCR engine
#: automatically (invariant 12): the configured engine is the single reader
#: for the document's shape, and a failed self-check parks the document for
#: review with the measured ratio instead of guessing another engine would
#: have read it better. The detail carries the ratio and the engine used.
INDIC_SELF_CHECK_FAILED = "indic_self_check_failed"
#: Stable review reason: the text layer is legacy-font Hindi (non-Unicode
#: Indic) and no tier could decode it - the transcript is still mojibake, so
#: it is never handed to the extraction LLM.
LEGACY_FONT_UNDECODABLE = "legacy_font_undecodable"
#: Stable downgrade code: a Unicode text layer plus a clean decoded OCR
#: sample proved the native text readable, so the full OCR was skipped and
#: the native text layer (T0) accepted. Recorded on the probe record and
#: counted as ``legacy_font_downgrade:<code>`` by the acquire stage.
NATIVE_DOWNGRADE_UNICODE_CLEAN_SAMPLE = "unicode_clean_sample"
_TRUTHY = {"1", "true", "yes", "on"}
#: Allowed compute devices. CPU and Docling's own ``auto`` detection are
#: forbidden: a model that silently lands on the CPU is the fallback invariant
#: 11 bans (force the GPU; batch smaller when VRAM is short; else fail).
_DEVICES = {"cuda"}
#: Default bounded page-range splits after a Docling CUDA OOM. Each split
#: halves the failing range, so 12 reaches a single page for documents up to
#: 4096 pages. Registry: ``acquire.yaml:backends.T1.oom_split_max_splits``.
_DEFAULT_OOM_SPLITS = 12

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- offline


def _enabled(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUTHY


def offline_enabled() -> bool:
    """Is the process banned from outbound network access?

    ``FMD_OFFLINE`` is the project switch; honouring ``HF_HUB_OFFLINE`` as well
    means a Hugging Face-only offline flag (set by a container or a shell) still
    produces a fast, named failure instead of a stalled artifact fetch.
    """
    return _enabled(os.environ.get("FMD_OFFLINE")) or _enabled(os.environ.get("HF_HUB_OFFLINE"))


def _enforce_offline_env() -> None:
    """Pin Hub clients offline before a heavy import gets a chance to call out."""
    if not offline_enabled():
        return
    os.environ["FMD_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def docling_device(policy: AcquirePolicy) -> str:
    """Resolve the Docling accelerator from env then registry: CUDA only.

    ``config/acquire.yaml:backends.T1.device`` is the source of truth; the
    ``FMD_DOCLING_DEVICE`` env var is a per-run override. ``cpu`` and ``auto``
    are refused with a named failure: ``auto`` is Docling's own implicit
    detection (a library fallback) and CPU compute is banned by AGENTS.md
    invariant 11. When VRAM is short the answer is a smaller batch, never a
    different device.
    """
    spec = policy.backend("T1")
    raw = os.environ.get("FMD_DOCLING_DEVICE") or getattr(spec, "device", None)
    if raw is None or not str(raw).strip():
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}docling_device_unset",
            "Docling needs an explicit CUDA device: set FMD_DOCLING_DEVICE=cuda "
            "(or backends.T1.device); cpu/auto are not allowed compute devices "
            "(invariant 11)",
        )
    value = str(raw).strip().lower()
    base = value.split(":", 1)[0]
    if base not in _DEVICES:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}invalid_docling_device",
            f"device {value!r} is not allowed: cpu/auto are not allowed compute "
            "devices (invariant 11); use cuda or cuda:N",
        )
    return value


def _preflight_cuda(device: str, policy: AcquirePolicy) -> None:
    """Fail loudly before allocating a model on an already-busy GPU.

    A local LLM server at 64k leaves only a sliver of a 16 GB card. Docling
    would then OOM *after* downloading/loading weights, which used to be caught
    as a generic tier fallback and reported as a clean run with zero claims.
    This check turns that into ``acquisition_failed:insufficient_gpu_memory``
    before the first allocation. Only ``cuda`` reaches it: anything else is a
    named failure, never a quiet CPU conversion (invariant 11).
    """
    if not device.startswith("cuda"):
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}invalid_docling_device",
            f"device {device!r} is not an allowed compute device; invariant 11 requires CUDA",
        )
    try:
        import torch
    except ImportError as exc:  # Docling itself is unusable without torch
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}torch_unavailable",
            "device=cuda requires torch (installed with Docling)",
        ) from exc
    if not torch.cuda.is_available():
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}cuda_unavailable",
            "device=cuda requested but torch.cuda.is_available() is false",
        )
    raw_min = getattr(policy.backend("T1"), "min_free_vram_gib", 1.0)
    try:
        minimum = float(raw_min)
    except (TypeError, ValueError) as exc:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}invalid_min_free_vram",
            f"backends.T1.min_free_vram_gib {raw_min!r} is not a number",
        ) from exc
    free_bytes, _total = torch.cuda.mem_get_info()
    free_gib = free_bytes / (1024**3)
    if free_gib < minimum:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}insufficient_gpu_memory",
            f"only {free_gib:.2f} GiB free, need >= {minimum:.2f} GiB; "
            "stop the local LLM server or use a smaller batch (cpu is not an "
            "allowed compute device; invariant 11)",
        )


def _is_oom(exc: BaseException) -> bool:
    """True for torch/CUDA allocation failures (type or message based).

    Docling wraps pipeline exceptions in a generic ``RuntimeError("Pipeline
    ... failed")`` with the real OOM as ``__cause__``, so the whole cause chain
    is inspected: classifying only the wrapper would route a CUDA OOM to the
    T0 text fallback (invariant 11).
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in {"OutOfMemoryError", "CudaError"}:
            return True
        text = str(current).lower()
        if "out of memory" in text or "outofmemory" in text:
            return True
        current = current.__cause__ or current.__context__
    return False


def docling_artifacts_path(policy: AcquirePolicy) -> Path | None:
    """The configured Docling artifact directory, or ``None``.

    Registry first (``config/acquire.yaml:backends.T1.artifacts_path``, which
    itself interpolates ``${FMD_DOCLING_ARTIFACTS:-}``), then the environment.
    """
    spec = policy.backend("T1")
    configured = getattr(spec, "artifacts_path", None) or os.environ.get("FMD_DOCLING_ARTIFACTS")
    value = str(configured or "").strip()
    return Path(value).expanduser() if value else None


def _require_docling_artifacts(path: Path | None) -> Path:
    """Fail *before* Docling constructs a model loader that would fetch."""
    if path is None:
        raise ArtifactsUnavailable(
            f"{ARTIFACTS_UNAVAILABLE_OFFLINE}: T1 (Docling) needs a local artifact cache "
            "and none is configured. Set FMD_DOCLING_ARTIFACTS (or "
            "acquire.yaml:backends.T1.artifacts_path) to a directory populated once, "
            "online, with `docling-tools models download`."
        )
    if not path.is_dir() or next(path.iterdir(), None) is None:
        raise ArtifactsUnavailable(
            f"{ARTIFACTS_UNAVAILABLE_OFFLINE}: T1 (Docling) artifact cache {str(path)!r} "
            "is missing or empty. Run `docling-tools models download` once with the "
            "network enabled (FMD_OFFLINE=0, HF_HUB_OFFLINE=0), then point "
            "FMD_DOCLING_ARTIFACTS at that directory."
        )
    return path


# --------------------------------------------------------------------------- policy


@dataclass(frozen=True)
class AcquirePolicy:
    """Acquisition thresholds (registry) plus router profile names (tiers.yaml)."""

    acquire: Any
    profiles: dict[str, str]
    adjudication_sample_rate: float

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        *,
        acquire: Any | None = None,
    ) -> AcquirePolicy:
        source = Path(path) if path is not None else TIERS_YAML
        data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{source}: tier policy must be a mapping")
        profiles = dict(data.get("profiles") or {})
        if acquire is None:
            from fmd.config import get_registry

            acquire = get_registry().acquire
        return cls(
            acquire=acquire,
            profiles={str(key): str(value) for key, value in profiles.items()},
            adjudication_sample_rate=float(acquire.tiers.adjudication_sample_rate),
        )

    @property
    def min_chars_per_page(self) -> int:
        return int(self.acquire.tiers.text_min_chars_per_page)

    @property
    def table_min_rows(self) -> int:
        return int(self.acquire.tiers.table_min_rows)

    @property
    def table_min_numeric_columns(self) -> int:
        return int(self.acquire.tiers.table_min_numeric_columns)

    @property
    def devanagari_forces_t2(self) -> bool:
        return bool(self.acquire.tiers.devanagari_forces_t2)

    @property
    def legacy_indic_forces_t2(self) -> bool:
        return bool(self.acquire.tiers.legacy_indic_forces_t2)

    @property
    def legacy_indic_min_score(self) -> int:
        return int(self.acquire.tiers.legacy_indic_min_score)

    @property
    def legacy_font_probe(self) -> bool:
        return bool(self.acquire.tiers.legacy_font_probe)

    @property
    def legacy_font_probe_min_score(self) -> int:
        return int(self.acquire.tiers.legacy_font_probe_min_score)

    @property
    def legacy_font_probe_min_legacy_share(self) -> float:
        return float(self.acquire.tiers.legacy_font_probe_min_legacy_share)

    @property
    def legacy_font_probe_min_unicode_share(self) -> float:
        return float(self.acquire.tiers.legacy_font_probe_min_unicode_share)

    @property
    def legacy_font_sample(self) -> bool:
        return bool(self.acquire.tiers.legacy_font_sample)

    @property
    def legacy_font_sample_pages(self) -> int:
        return int(self.acquire.tiers.legacy_font_sample_pages)

    @property
    def legacy_font_families(self) -> tuple[str, ...]:
        return tuple(str(family).lower() for family in self.acquire.tiers.legacy_font_families)

    @property
    def devanagari_min_chars(self) -> int:
        return int(self.acquire.tiers.devanagari_min_chars)

    @property
    def devanagari_min_share(self) -> float:
        return float(self.acquire.tiers.devanagari_min_share)

    @property
    def t1_table_confidence_min(self) -> float:
        return float(self.acquire.tiers.t1_table_confidence_min)

    @property
    def indic_self_check_min_ratio(self) -> float:
        return float(self.acquire.tiers.t2_indic_self_check_min_ratio)

    @property
    def indic_self_check_min_chars(self) -> int:
        return int(self.acquire.tiers.t2_indic_self_check_min_chars)

    @property
    def indic_self_check_min_line_chars(self) -> int:
        return int(self.acquire.tiers.t2_indic_self_check_min_line_chars)

    @property
    def anomaly(self) -> Any:
        return self.acquire.anomaly

    @property
    def bbox(self) -> Any:
        return self.acquire.bbox

    def backend(self, tier: str) -> Any:
        try:
            return self.acquire.backends[tier]
        except KeyError as exc:  # validated at registry load; defensive here
            raise TierUnavailable(f"acquire.yaml has no backend configured for {tier}") from exc

    def profile_for(self, tier: str) -> str:
        return self.profiles.get(tier, "bulk_extract")


# Backwards-compatible name used by the extraction package.
TierPolicy = AcquirePolicy


@dataclass(frozen=True)
class TierDecision:
    tier: str
    reasons: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"tier": self.tier, "reasons": list(self.reasons)}


# --------------------------------------------------------------------------- probing


def _devanagari_evidence(text: str) -> tuple[int, float]:
    """``(devanagari codepoints, share of script letters)`` for a text layer.

    The share denominator is Devanagari + ASCII letters, the same quantity the
    Indic self-check measures, so routing and the self-check cannot disagree
    about whether a document is Devanagari-bearing.
    """
    devanagari = sum(1 for char in text if ord(char) in _DEVANAGARI)
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    total = devanagari + latin
    return devanagari, (devanagari / total if total else 0.0)


def _page_char_counts(doc: ExtractedDoc) -> tuple[tuple[int, int], ...]:
    """``(page_no, stripped chars)`` per known page, ascending.

    The page universe is the document's page geometry / page map (every page
    of the PDF, including pages with no blocks — that is exactly where an
    image-only page hides). Block text is summed per page when blocks exist;
    otherwise the canonical text is sliced by the page spans. A page outside
    the universe cannot be judged and is not invented.
    """
    universe = {page.page_no for page in doc.pages} | {span.page for span in doc.page_map}
    if doc.blocks:
        counts: dict[int, int] = dict.fromkeys(universe, 0)
        for block in doc.blocks:
            counts[block.page_no] = counts.get(block.page_no, 0) + len(block.text.strip())
        if not universe:
            universe = set(counts)
        return tuple(sorted((page_no, counts[page_no]) for page_no in universe))
    spans = {span.page: span for span in doc.page_map}
    return tuple(
        (
            page_no,
            len(doc.text[spans[page_no].char_start : spans[page_no].char_end].strip())
            if page_no in spans
            else 0,
        )
        for page_no in sorted(universe)
    )


def probe(doc: ExtractedDoc, policy: AcquirePolicy | None = None) -> ScanProfile:
    policy = policy or AcquirePolicy.load()
    pages = max(len(doc.pages or doc.page_map), 1)
    # Whitespace-only text (a scan's page breaks) is not a text layer: a PDF
    # with 14 pages and 26 newlines is image-only, not "sparse text".
    stripped = doc.text.strip()
    chars = len(stripped)
    devanagari_chars, devanagari_share = _devanagari_evidence(stripped)
    return ScanProfile(
        page_count=pages,
        char_count=chars,
        chars_per_page=chars / pages,
        devanagari_chars=devanagari_chars,
        devanagari_share=devanagari_share,
        legacy_indic=detect_legacy_font_indic(stripped, min_score=policy.legacy_indic_min_score)
        is not None,
        tables_detected=bool(doc.tables)
        or _looks_like_tables(
            stripped,
            min_rows=policy.table_min_rows,
            min_numeric_columns=policy.table_min_numeric_columns,
        ),
        two_column=doc.two_column,
        table_confidence=doc.table_confidence,
        image_only=chars == 0,
        image_only_pages=tuple(page_no for page_no, count in _page_char_counts(doc) if count == 0),
    )


def plan_tiers(profile: ScanProfile, policy: AcquirePolicy | None = None) -> TierDecision:
    """Cheapest tier that can plausibly answer, with stable reason codes."""
    policy = policy or AcquirePolicy.load()
    reasons: list[str] = []
    if policy.devanagari_forces_t2 and _devanagari_is_routing_evidence(profile, policy):
        reasons.append("devanagari")
        return TierDecision("T2", tuple(reasons))
    if policy.legacy_indic_forces_t2 and profile.legacy_indic:
        # Legacy-font Hindi has no Devanagari codepoints in the text layer, so
        # the check above cannot see it. OCR/vision reads the rendered glyphs.
        reasons.append("legacy_font_indic")
        return TierDecision("T2", tuple(reasons))
    if profile.image_only:
        reasons.append("image_only")
        return TierDecision("T2", tuple(reasons))
    if profile.image_only_pages and profile.char_count > 0:
        # Mixed document: some pages carry a text layer, others have none
        # (scanned/image pages — or genuinely blank pages, indistinguishable
        # at probe time). The whole-document mean must not wave this through
        # as T0/T1 and silently drop the unlayered pages: the OCR tier is
        # the only tier that can read them, so it owns the document. If OCR
        # is unavailable the dispatcher parks to T3 with the page-loss pages
        # stamped, never a silent absence.
        reasons.append("mixed_image_only_pages")
        return TierDecision("T2", tuple(reasons))
    if profile.tables_detected:
        reasons.append("tables_detected")
    if profile.two_column:
        reasons.append("two_column")
    if (
        profile.table_confidence is not None
        and profile.table_confidence < policy.t1_table_confidence_min
    ):
        reasons.append("low_table_confidence")
        return TierDecision("T2", tuple(reasons))
    if profile.chars_per_page < policy.min_chars_per_page:
        reasons.append("sparse_text_layer")
        return TierDecision("T1", tuple(reasons))
    if reasons:
        return TierDecision("T1", tuple(reasons))
    return TierDecision("T0", ("clean_text_layer",))


def _devanagari_is_routing_evidence(profile: ScanProfile, policy: AcquirePolicy) -> bool:
    """Is Devanagari a real property of this document or a stray glyph?

    Two floors: a count (one glyph read off a logo is not Hindi) and a share of
    script letters (39 Devanagari characters in a 42k-character English report
    are two prayer marks). A sparse text layer is exempt from the share floor:
    when the layer is only page furniture, every character it carries is
    proportionally more meaningful.
    """
    if profile.devanagari_chars < policy.devanagari_min_chars:
        return False
    if profile.chars_per_page < policy.min_chars_per_page:
        return True
    return profile.devanagari_share >= policy.devanagari_min_share


def select_tier(profile: ScanProfile, policy: AcquirePolicy | None = None) -> str:
    return plan_tiers(profile, policy).tier


def _looks_like_tables(text: str, *, min_rows: int, min_numeric_columns: int) -> bool:
    rows = 0
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) < min_numeric_columns + 1:
            continue
        numeric = sum(1 for token in tokens if _is_numeric_token(token))
        if numeric >= min_numeric_columns:
            rows += 1
            if rows >= min_rows:
                return True
    return False


def _is_numeric_token(token: str) -> bool:
    cleaned = token.strip(",.;:()[]|%₹$£€")
    return bool(cleaned) and cleaned.replace(".", "", 1).replace(",", "").isdigit()


def _two_column_page(page: dict[str, Any]) -> bool:
    blocks = page.get("blocks") or []
    if len(blocks) < 4:
        return False
    width = float(page.get("width") or 0)
    if width <= 0:
        return False
    midpoint = width / 2
    left = sum(1 for block in blocks if float(block["bbox"][2]) <= midpoint)
    right = sum(1 for block in blocks if float(block["bbox"][0]) >= midpoint)
    return left >= 2 and right >= 2


# --------------------------------------------------------------------------- T0


def t0_extract(data: bytes, *, policy: AcquirePolicy | None = None) -> ExtractedDoc:
    """Born-digital text via pdftext (lazy import; per-glyph provenance).

    APPROVED CPU EXCEPTION, ROOM FOR IMPROVEMENT: pdftext/pdfium extract the
    text layer on the host CPU; no GPU text-extraction path exists today.
    Revisit if one appears. Census:
    docs/product-development-cycle/decisions/cpu-exceptions.md (row 1).
    """
    extraction = _import_pdftext()
    path = _write_temp(data)
    try:
        try:
            pages = extraction.dictionary_output(
                str(path), sort=True, keep_chars=True, flatten_pdf=False, disable_links=True
            )
        except Exception as exc:  # pdftext/pdfium error types vary by version
            raise TierUnavailable(f"pdftext could not read the PDF: {exc}") from exc
    finally:
        path.unlink(missing_ok=True)
    return _pdftext_doc(pages, policy=policy)


def _import_pdftext() -> Any:
    try:
        return importlib.import_module("pdftext.extraction")
    except ImportError as exc:
        raise TierUnavailable(
            "T0 (pdftext) is not installed. Install the extraction extra with "
            "`uv sync --all-extras`, or the dispatcher will report the missing tier."
        ) from exc


def _pdftext_doc(
    pages: list[dict[str, Any]], *, policy: AcquirePolicy | None = None
) -> ExtractedDoc:
    blocks: list[TextBlock] = []
    geoms: list[PageGeometry] = []
    two_column = False
    for page in pages:
        page_no = int(page.get("page", 0)) + 1
        if _two_column_page(page):
            two_column = True
        width = float(page.get("width") or 0)
        height = float(page.get("height") or 0)
        bbox = tuple(float(value) for value in page.get("bbox") or (0, 0, width, height))
        geoms.append(
            PageGeometry(
                page_no=page_no,
                width=width,
                height=height,
                bbox=bbox,  # type: ignore[arg-type]
                char_start=0,
                char_end=0,
            )
        )
        for block in page.get("blocks") or []:
            for line in block.get("lines") or []:
                line_parts: list[str] = []
                line_boxes: list[tuple[float, float, float, float]] = []
                line_indexes: list[int] = []
                glyph = True
                for span in line.get("spans") or []:
                    text = str(span.get("text") or "")
                    if not text or not text.strip():
                        continue
                    line_parts.append(text)
                    chars = span.get("chars") or []
                    if len(chars) == len(text):
                        line_boxes.extend(
                            tuple(float(value) for value in char["bbox"]) for char in chars
                        )
                        line_indexes.extend(int(char["char_idx"]) for char in chars)
                    else:
                        glyph = False
                line_text = "".join(line_parts)
                if not line_text:
                    continue
                line_bbox = line.get("bbox")
                bbox = tuple(float(value) for value in line_bbox) if line_bbox is not None else None
                blocks.append(
                    TextBlock(
                        page_no=page_no,
                        text=line_text,
                        bbox=bbox,  # type: ignore[arg-type]
                        granularity="glyph" if glyph else "span",
                        char_boxes=tuple(line_boxes) if glyph else None,
                        char_indexes=tuple(line_indexes) if glyph else None,
                    )
                )

    canonical = build_canonical(
        blocks,
        geoms,
        outline_policy=_outline_policy(policy),
    )
    return ExtractedDoc(
        text=canonical.text,
        page_map=[
            PageSpan(page=page.page_no, char_start=page.char_start, char_end=page.char_end)
            for page in canonical.pages
        ],
        tables=[],
        tier="T0",
        tool="pdftext",
        tool_version=_version("pdftext"),
        canonical=canonical,
        pages=canonical.pages,
        blocks=tuple(blocks),
        bbox_granularity=canonical.granularity,
        two_column=two_column,
    )


# --------------------------------------------------------------------------- T1


def t1_extract(
    data: bytes,
    *,
    converter: Any | None = None,
    policy: AcquirePolicy | None = None,
) -> ExtractedDoc:
    """Docling layout + tables. Lazy import: the base image does not ship it.

    Offline mode (``FMD_OFFLINE=1``) never lets Docling reach Hugging Face: the
    cache path must already exist, otherwise this raises
    :class:`ArtifactsUnavailable` immediately. An injected ``converter`` is used
    as-is (tests and the native text-only probe need no artifacts).
    """
    policy = policy or AcquirePolicy.load()
    _enforce_offline_env()
    device: str | None = None
    if converter is None:
        artifacts = docling_artifacts_path(policy)
        if offline_enabled():
            _require_docling_artifacts(artifacts)
        device = docling_device(policy)
        # PyTorch's caching allocator fragments under a co-resident LLM;
        # expandable segments let it grow/shrink instead of failing late.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        _preflight_cuda(device, policy)
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:
            raise TierUnavailable(
                "T1 (Docling) is not installed. Install the extraction extra with "
                "`uv sync --all-extras`, or the dispatcher will park the document for review."
            ) from exc
        converter = _docling_converter(DocumentConverter, artifacts, device=device)

    path = _write_temp(data)
    try:
        items, oom_notes = _docling_convert(converter, path, policy, device=device)
    finally:
        path.unlink(missing_ok=True)
    doc = _docling_extracted(items, policy)
    return replace(doc, notes=doc.notes + oom_notes) if oom_notes else doc


@dataclass
class _DoclingItems:
    """Docling blocks/tables/page sizes, mergeable across page-range chunks.

    A page-range retry converts a sub-range of the same PDF; each chunk's
    block and table stream is appended in ascending page order, so every page
    appears exactly once and in document order. A table that spans a chunk
    boundary is parsed per chunk (the retry path only runs after an OOM, where
    the alternative is losing the document).
    """

    blocks: list[TextBlock] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    heights: dict[int, float] = field(default_factory=dict)
    widths: dict[int, float] = field(default_factory=dict)

    def merge(self, other: _DoclingItems) -> None:
        self.blocks.extend(other.blocks)
        self.tables.extend(other.tables)
        self.heights.update(other.heights)
        self.widths.update(other.widths)


@dataclass
class _OomSplitState:
    """Bounded, recorded page-range splits for one document's conversion."""

    max_splits: int
    splits: int = 0
    #: One short note per split, persisted on the ExtractedDoc (audit trail).
    notes: list[str] = field(default_factory=list)
    #: Page ranges that hit the OOM, in attempt order (failure detail).
    attempted: list[str] = field(default_factory=list)

    def record(self, start: int, end: int, exc: BaseException) -> bool:
        """Record one OOM; return whether another split is allowed."""
        self.attempted.append(f"{start}-{end}")
        if self.splits >= self.max_splits:
            return False
        self.splits += 1
        mid = (start + end) // 2
        note = (
            f"docling_oom_split pages={start}-{end} -> {start}-{mid},{mid + 1}-{end}: "
            f"{_oom_detail(exc)}"
        )
        self.notes.append(note)
        logger.warning("%s", note)
        return True


def _oom_detail(exc: BaseException) -> str:
    """First line of an OOM message, bounded (never a multi-KB dump)."""
    first = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
    return first[:160]


def _pdf_page_count(path: Path) -> int | None:
    """Page count of the PDF container, or ``None`` when it cannot be read.

    Only used to size the OOM retry: a conversion that cannot be split is still
    attempted once and fails honestly on OOM. pypdfium2 is the same reader the
    OCR tier rasterises with; a T1-only install without it simply cannot split.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        logger.debug("docling OOM split: pypdfium2 unavailable, page count unknown: %s", exc)
        return None
    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as exc:  # not a PDF (test fixtures) or a damaged container
        logger.debug("docling OOM split: page count unavailable for %s: %s", path, exc)
        return None
    try:
        return len(pdf)
    finally:
        pdf.close()


def _docling_oom_split_budget(policy: AcquirePolicy) -> int:
    """Configured split bound (``acquire.yaml:backends.T1.oom_split_max_splits``)."""
    raw = getattr(policy.backend("T1"), "oom_split_max_splits", _DEFAULT_OOM_SPLITS)
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}invalid_docling_oom_split_budget",
            f"backends.T1.oom_split_max_splits {raw!r} is not an integer",
        ) from exc
    if value < 0:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}invalid_docling_oom_split_budget",
            f"backends.T1.oom_split_max_splits must be >= 0, got {value}",
        )
    return value


def _docling_convert(
    converter: Any,
    path: Path,
    policy: AcquirePolicy,
    *,
    device: str | None,
) -> tuple[_DoclingItems, tuple[str, ...]]:
    """Convert a PDF with bounded page-range retries on a CUDA OOM.

    Docling exposes ``page_range`` on ``DocumentConverter.convert``; halving the
    failing range is the only memory lever that reuses the already-loaded
    pipeline (changing ``images_scale``/batch sizes alters the pipeline options
    hash and would rebuild/reload the models). Never another device: the
    converter is pinned to CUDA, and a single page that still OOMs fails with
    the stable ``acquisition_failed:docling_cuda_oom`` reason.
    """
    page_count = _pdf_page_count(path)
    if page_count is None or page_count < 2:
        try:
            result = converter.convert(str(path))
        except Exception as exc:  # docling raises model/runtime specific errors
            if _is_oom(exc):
                raise AcquisitionFailed(
                    f"{ACQUISITION_FAILED_PREFIX}docling_cuda_oom",
                    f"Docling ran out of memory on device {device or 'injected'} and the "
                    f"document cannot be split (page count unavailable): {exc}",
                ) from exc
            raise TierUnavailable(f"Docling conversion failed: {exc}") from exc
        return _docling_items(getattr(result, "document", result)), ()

    state = _OomSplitState(max_splits=_docling_oom_split_budget(policy))
    items = _docling_convert_split(converter, path, 1, page_count, state, device=device)
    return items, tuple(state.notes)


def _docling_convert_split(
    converter: Any,
    path: Path,
    start: int,
    end: int,
    state: _OomSplitState,
    *,
    device: str | None,
) -> _DoclingItems:
    """Convert ``start..end`` (inclusive), splitting on OOM until the bound."""
    try:
        result = converter.convert(str(path), page_range=(start, end))
    except Exception as exc:
        if not _is_oom(exc):
            raise TierUnavailable(f"Docling conversion failed: {exc}") from exc
        if start == end:
            raise AcquisitionFailed(
                f"{ACQUISITION_FAILED_PREFIX}docling_cuda_oom",
                f"Docling ran out of memory on a single page {start} on device "
                f"{device or 'injected'} after {state.splits} split(s) "
                f"(attempted ranges: {', '.join(state.attempted)}); the page does not "
                f"fit at any work unit. No CPU fallback (invariant 11): {_oom_detail(exc)}",
            ) from exc
        if not state.record(start, end, exc):
            raise AcquisitionFailed(
                f"{ACQUISITION_FAILED_PREFIX}docling_cuda_oom",
                f"Docling ran out of memory on pages {start}-{end} on device "
                f"{device or 'injected'} and the page-range split budget "
                f"({state.max_splits}) is exhausted (attempted ranges: "
                f"{', '.join(state.attempted)}). No CPU fallback (invariant 11): "
                f"{_oom_detail(exc)}",
            ) from exc
        mid = (start + end) // 2
        items = _docling_convert_split(converter, path, start, mid, state, device=device)
        items.merge(_docling_convert_split(converter, path, mid + 1, end, state, device=device))
        return items
    return _docling_items(getattr(result, "document", result))


def _docling_converter(factory: Any, artifacts: Path | None, *, device: str) -> Any:
    """Build a converter pinned to the configured local artifacts and CUDA device."""
    if not device or not device.startswith("cuda"):
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}invalid_docling_device",
            f"device {device!r} is not an allowed compute device; invariant 11 requires CUDA",
        )
    # The one GPU cannot hold the 26B text model and Docling's CUDA context at
    # once (16 GB card): a real converter is built only inside a phase window
    # (server stopped, VRAM verified free). Before the docling import so the
    # refusal is the reason, not a missing-extra error.
    from fmd.orchestrate.gpu_phases import require_cuda_window

    require_cuda_window("docling/T1")
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import PdfFormatOption

    options = PdfPipelineOptions()
    # Docling OCR stays OFF — a justified, permanent setting, not a hotfix
    # toggle (the FMD_DOCLING_OCR env opt-in is deleted): PdfPipelineOptions
    # exposes do_ocr only converter-globally (this wrapper pins options at
    # construction; page_range exists on convert() but cannot flip OCR per
    # page), and enabling it globally OCRs every born-digital page with
    # Docling's built-in OCR, which measured unbounded and stalled runs for
    # hours (prompts/cloud/FMD-CLOUD-014-acquisition-bounds.md). Image pages
    # are owned by T2 instead: probe() detects them per page
    # (mixed_image_only_pages / image_only) and routes the document to the
    # configured OCR tier, with page-loss stamped if OCR cannot run. T1
    # therefore never silently drops a scanned page — it escalates.
    # Residual measurement (GPU queue): whether a pinned Docling version
    # offers a per-page OCR toggle (or a second OCR-enabled converter over
    # sliced image pages is worth its table-structure gain over T2) —
    # decide via scripts/ocr_validate.py --ground-truth, not by re-enabling
    # the global switch.
    options.do_ocr = False
    if artifacts is not None:
        options.artifacts_path = str(artifacts)
    # Never leave AcceleratorOptions unset: Docling's own default is `auto`,
    # which silently lands on the CPU when no GPU is detected (invariant 11).
    options.accelerator_options = AcceleratorOptions(device=device)
    return factory(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def _docling_items(document: Any) -> _DoclingItems:
    """Docling document → blocks, tables and page sizes (no canonical text)."""
    pages_meta = getattr(document, "pages", None) or {}
    items = _DoclingItems()
    for page_no, page in pages_meta.items():
        size = getattr(page, "size", None)
        number = int(getattr(page, "page_no", page_no))
        items.heights[number] = float(getattr(size, "height", 0.0) or 0.0)
        items.widths[number] = float(getattr(size, "width", 0.0) or 0.0)
    heights = items.heights

    blocks: list[TextBlock] = []
    tables: list[Table] = []
    for item, _level in document.iterate_items():
        page_no, bbox = _docling_prov(item, heights)
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip() and bbox is not None:
            blocks.append(
                TextBlock(
                    page_no=page_no,
                    text=text,
                    bbox=bbox,
                    granularity="span",
                    outline_label=_docling_label(item),
                )
            )
        data = _field(item, "data")
        cells = _field(data, "table_cells")
        if cells:
            association = associate_headers(cells)
            conf = table_confidence(cells)
            rows = _docling_rows(data, cells)
            tables.append(
                Table(
                    rows=rows,
                    page=page_no,
                    cells=association.cells,
                    column_header_uncertain=association.column_header_uncertain,
                    confidence=conf,
                )
            )
            for cell in cells:
                cell_text = str(_field(cell, "text", "") or "")
                cell_bbox = _cell_bbox(cell, page_no, heights)
                if cell_text.strip() and cell_bbox is not None:
                    blocks.append(
                        TextBlock(
                            page_no=page_no,
                            text=cell_text,
                            bbox=cell_bbox,
                            granularity="span",
                        )
                    )
    items.blocks = blocks
    items.tables = tables
    return items


def _docling_extracted(items: _DoclingItems, policy: AcquirePolicy) -> ExtractedDoc:
    """Merged Docling items → one canonical ExtractedDoc."""
    blocks = items.blocks
    tables = items.tables
    heights = items.heights
    widths = items.widths
    geoms = [
        PageGeometry(
            page_no=page_no,
            width=widths.get(page_no, 0.0),
            height=heights.get(page_no, 0.0),
            bbox=(0.0, 0.0, widths.get(page_no, 0.0), heights.get(page_no, 0.0)),
            char_start=0,
            char_end=0,
        )
        for page_no in sorted(heights or {1: 0.0})
    ]
    if not geoms and blocks:
        pages = sorted({block.page_no for block in blocks})
        geoms = [
            PageGeometry(
                page_no=p,
                width=0.0,
                height=0.0,
                bbox=(0.0, 0.0, 0.0, 0.0),
                char_start=0,
                char_end=0,
            )
            for p in pages
        ]
    canonical = build_canonical(blocks, geoms, outline_policy=_outline_policy(policy))
    confidences = [table.confidence for table in tables if table.confidence is not None]
    return ExtractedDoc(
        text=canonical.text,
        page_map=[
            PageSpan(page=page.page_no, char_start=page.char_start, char_end=page.char_end)
            for page in canonical.pages
        ],
        tables=tables,
        tier="T1",
        tool="docling",
        tool_version=_version("docling"),
        canonical=canonical,
        pages=canonical.pages,
        blocks=tuple(blocks),
        bbox_granularity=canonical.granularity,
        table_confidence=min(confidences) if confidences else None,
    )


def _docling_label(item: Any) -> str | None:
    """The Docling item label (``section_header``, ``title``, ...), normalised.

    Docling enums stringify as ``DocItemLabel.SECTION_HEADER`` on some
    versions, so ``.value`` is preferred; the outline builder decides which
    labels are headings and which are page furniture.
    """
    raw = getattr(item, "label", None)
    if raw is None:
        return None
    value = getattr(raw, "value", raw)
    text = str(value or "").strip().lower()
    return text or None


def _outline_policy(policy: AcquirePolicy | None) -> OutlinePolicy:
    """Heading thresholds from ``config/acquire.yaml:outline`` (or defaults)."""
    return OutlinePolicy.from_acquire(policy.acquire if policy is not None else None)


def _docling_prov(
    item: Any, heights: dict[int, float]
) -> tuple[int, tuple[float, float, float, float] | None]:
    prov = getattr(item, "prov", None) or []
    if not prov:
        return 1, None
    first = prov[0]
    page_no = int(getattr(first, "page_no", 1) or 1)
    bbox = getattr(first, "bbox", None)
    return page_no, _to_top_left(bbox, heights.get(page_no))


def _field(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _cell_bbox(
    cell: Any, page_no: int, heights: dict[int, float]
) -> tuple[float, float, float, float] | None:
    return _to_top_left(_field(cell, "bbox"), heights.get(page_no))


def _to_top_left(bbox: Any, page_height: float | None) -> tuple[float, float, float, float] | None:
    if bbox is None:
        return None
    try:
        if hasattr(bbox, "to_top_left_origin"):
            converted = bbox.to_top_left_origin(page_height or 0.0)
            return (
                float(converted.l),
                float(converted.t),
                float(converted.r),
                float(converted.b),
            )
        values = tuple(float(value) for value in bbox)
    except (TypeError, ValueError, AttributeError):
        return None
    if len(values) != 4:
        return None
    return values  # type: ignore[return-value]


def _docling_rows(data: Any, cells: list[Any]) -> list[list[str]]:
    num_rows = int(_field(data, "num_rows", 0) or 0)
    num_cols = int(_field(data, "num_cols", 0) or 0)
    if num_rows <= 0 or num_cols <= 0:
        return []
    rows = [["" for _ in range(num_cols)] for _ in range(num_rows)]
    for cell in cells:
        row = int(_field(cell, "start_row_offset_idx", 0) or 0)
        col = int(_field(cell, "start_col_offset_idx", 0) or 0)
        if 0 <= row < num_rows and 0 <= col < num_cols:
            rows[row][col] = str(_field(cell, "text", "") or "")
    return rows


# --------------------------------------------------------------------------- T2


class OCRBackend(Protocol):
    def extract(self, data: bytes) -> dict[str, Any]: ...


#: T2 engine selection matrix (``backends.T2.backend``). ``rapidocr`` runs the
#: PP-OCR ONNX graphs in-process (the runner, not a model); ``qwen3vl`` and
#: ``paddleocr`` speak the shared ``/extract`` HTTP contract through
#: ``endpoint_env``. Qwen3-VL is never the default and never removed.
T2_BACKENDS = ("rapidocr", "qwen3vl", "paddleocr")


def t2_backend(policy: AcquirePolicy) -> str:
    """The configured T2 engine, validated against the selection matrix."""
    spec = policy.backend("T2")
    backend = str(getattr(spec, "backend", "") or "qwen3vl").strip().lower()
    if backend not in T2_BACKENDS:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}unknown_t2_backend",
            f"backends.T2.backend {backend!r} is not one of {', '.join(T2_BACKENDS)}",
        )
    return backend


def _rapidocr_extract(data: bytes, *, spec: Any, policy: AcquirePolicy) -> ExtractedDoc:
    """In-process RapidOCR (PP-OCR) T2 — no HTTP service, no endpoint env."""
    settings = RapidOCRSettings.from_spec(spec, env=dict(os.environ))
    backend = RapidOCRBackend(settings)
    payload = backend.extract(data)
    return _ocr_doc(payload, tier="T2", spec=spec, policy=policy)


def t2_extract(
    data: bytes,
    *,
    backend: OCRBackend | None = None,
    endpoint: str | None = None,
    policy: AcquirePolicy | None = None,
    timeout: float = 120.0,
) -> ExtractedDoc:
    """T2 OCR through the configured backend (rapidocr | qwen3vl | paddleocr)."""
    policy = policy or AcquirePolicy.load()
    spec = policy.backend("T2")
    if backend is not None:
        return _ocr_tier(
            "T2",
            data,
            spec=spec,
            backend=backend,
            endpoint=endpoint,
            timeout=timeout,
            policy=policy,
        )
    if t2_backend(policy) == "rapidocr":
        return _rapidocr_extract(data, spec=spec, policy=policy)
    return _ocr_tier(
        "T2",
        data,
        spec=spec,
        backend=None,
        endpoint=endpoint,
        timeout=timeout,
        policy=policy,
    )


def _ocr_tier(
    tier: str,
    data: bytes,
    *,
    spec: Any,
    backend: OCRBackend | None,
    endpoint: str | None,
    timeout: float,
    policy: AcquirePolicy,
) -> ExtractedDoc:
    if backend is not None:
        payload = backend.extract(data)
        return _ocr_doc(payload, tier=tier, spec=spec, policy=policy)
    base = (endpoint or os.environ.get(spec.endpoint_env or "") or "").strip()
    if not base:
        raise TierUnavailable(
            f"{tier} ({spec.model}) needs a vLLM endpoint: set {spec.endpoint_env} or pass "
            "a backend. This tier is interface-only until an endpoint is configured."
        )
    try:
        response = httpx.post(
            base.rstrip("/") + "/extract",
            json={"pdf_base64": base64.b64encode(data).decode("ascii")},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise TierUnavailable(f"{tier} endpoint {base!r} failed: {exc}") from exc
    if not isinstance(payload, dict):
        raise TierUnavailable(f"{tier} endpoint returned a non-object response")
    return _ocr_doc(payload, tier=tier, spec=spec, policy=policy)


def _ocr_doc(
    payload: dict[str, Any],
    *,
    tier: str,
    spec: Any,
    policy: AcquirePolicy,
) -> ExtractedDoc:
    raw_blocks = payload.get("blocks") or []
    blocks: list[TextBlock] = []
    if raw_blocks:
        for order, raw in enumerate(raw_blocks):
            if not isinstance(raw, dict):
                continue
            text = raw.get("block_content") or raw.get("text") or ""
            if not str(text).strip():
                continue
            page_no = int(raw.get("page") or raw.get("page_no") or 1)
            bbox = raw.get("block_bbox") or raw.get("bbox")
            blocks.append(
                TextBlock(
                    page_no=page_no,
                    text=str(text),
                    bbox=(tuple(float(value) for value in bbox) if bbox is not None else None),  # type: ignore[arg-type]
                    granularity="block",
                    block_id=int(raw.get("block_order", order)),
                )
            )
        blocks.sort(key=lambda block: (block.page_no, block.block_id or 0))
        geoms = _ocr_pages(payload, blocks)
        canonical = build_canonical(blocks, geoms, outline_policy=_outline_policy(policy))
        text = canonical.text
    else:
        text = str(payload.get("text") or "")
        if not text.strip():
            raise TierUnavailable(f"{tier} backend returned no text")
        page_bbox = payload.get("page_bbox")
        canonical = build_canonical(
            [
                TextBlock(
                    page_no=1,
                    text=text,
                    bbox=(
                        tuple(float(value) for value in page_bbox)
                        if page_bbox is not None
                        else None
                    ),  # type: ignore[arg-type]
                    granularity="block",
                )
            ],
            [
                PageGeometry(
                    page_no=1,
                    width=float(payload.get("width") or 0.0),
                    height=float(payload.get("height") or 0.0),
                    bbox=(
                        tuple(float(value) for value in page_bbox)
                        if page_bbox is not None
                        else (0.0, 0.0, 0.0, 0.0)
                    ),  # type: ignore[arg-type]
                    char_start=0,
                    char_end=0,
                )
            ],
            outline_policy=_outline_policy(policy),
        )

    tables = _ocr_tables(payload.get("tables") or [])
    confidences = [table.confidence for table in tables if table.confidence is not None]
    table_conf = payload.get("table_confidence")
    if table_conf is None and confidences:
        table_conf = min(confidences)
    return ExtractedDoc(
        text=text,
        page_map=[
            PageSpan(page=page.page_no, char_start=page.char_start, char_end=page.char_end)
            for page in canonical.pages
        ],
        tables=tables,
        tier=tier,
        tool=str(payload.get("tool") or spec.tool),
        tool_version=payload.get("tool_version"),
        canonical=canonical,
        pages=canonical.pages,
        blocks=tuple(blocks),
        bbox_granularity=str(spec.granularity),
        table_confidence=float(table_conf) if table_conf is not None else None,
        engine_meta=_engine_meta_of(payload, spec),
    )


def _engine_meta_of(payload: dict[str, Any], spec: Any) -> dict[str, Any] | None:
    """Engine provenance from the payload, synthesised for HTTP backends.

    The in-process RapidOCR backend ships a full ``engine_meta`` block; the
    ``/extract`` HTTP services report ``engine`` / ``tool_version`` / ``model``
    keys, which are folded into the same shape so every OCR path records
    engine + version + model ids (never silently mixed).
    """
    explicit = payload.get("engine_meta")
    if isinstance(explicit, dict):
        return dict(explicit)
    engine = payload.get("engine") or payload.get("tool")
    if engine is None:
        return None
    model_ids = payload.get("model_ids")
    if not isinstance(model_ids, dict):
        model = payload.get("model")
        model_ids = {"model": model} if model else {}
    return {
        "engine": str(engine),
        "engine_version": payload.get("engine_version") or payload.get("tool_version"),
        "model_ids": model_ids,
        "device": payload.get("device"),
        "device_reason": payload.get("device_reason"),
        "granularity": str(spec.granularity),
    }


def _ocr_pages(payload: dict[str, Any], blocks: list[TextBlock]) -> list[PageGeometry]:
    raw_pages = payload.get("pages") or []
    geoms: list[PageGeometry] = []
    for raw in raw_pages:
        if not isinstance(raw, dict):
            continue
        page_no = int(raw.get("page") or raw.get("page_no") or 1)
        width = float(raw.get("width") or 0.0)
        height = float(raw.get("height") or 0.0)
        bbox = raw.get("bbox") or (0.0, 0.0, width, height)
        geoms.append(
            PageGeometry(
                page_no=page_no,
                width=width,
                height=height,
                bbox=tuple(float(value) for value in bbox),  # type: ignore[arg-type]
                char_start=0,
                char_end=0,
            )
        )
    if geoms:
        return geoms
    pages = sorted({block.page_no for block in blocks})
    for page_no in pages:
        boxes = [block.bbox for block in blocks if block.page_no == page_no and block.bbox]
        if boxes:
            bbox = (
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes),
            )
        else:
            bbox = (0.0, 0.0, 0.0, 0.0)
        geoms.append(
            PageGeometry(
                page_no=page_no,
                width=bbox[2],
                height=bbox[3],
                bbox=bbox,
                char_start=0,
                char_end=0,
            )
        )
    return geoms


def _ocr_tables(raw_tables: list[Any]) -> list[Table]:
    tables: list[Table] = []
    for raw in raw_tables:
        rows: list[list[str]] | None = None
        page: int | None = None
        if isinstance(raw, dict):
            candidate = raw.get("rows")
            if isinstance(candidate, list):
                rows = [[str(cell) for cell in row] for row in candidate if isinstance(row, list)]
            page = raw.get("page")
        elif isinstance(raw, list) and raw and all(isinstance(row, list) for row in raw):
            rows = [[str(cell) for cell in row] for row in raw]
        if rows:
            tables.append(Table(rows=rows, page=page))
    return tables


def indic_self_check(text: str, *, min_line_chars: int) -> float:
    """Share of script letters that are Devanagari on Devanagari-bearing lines.

    Only lines carrying at least ``min_line_chars`` Devanagari codepoints are
    judged: one stray glyph on an English line is an OCR misread, not evidence
    about the document's script, and must not drag the ratio down. A decoder
    that emits Latin mojibake for a Hindi block scores near 0; a correct
    (possibly English-mixed) Hindi block scores high. Deterministic and
    model-free.
    """
    relevant: list[str] = []
    for line in text.splitlines():
        if sum(1 for char in line if ord(char) in _DEVANAGARI) >= min_line_chars:
            relevant.append(line)
    if not relevant:
        return 1.0
    devanagari = 0
    latin = 0
    for line in relevant:
        for char in line:
            if ord(char) in _DEVANAGARI:
                devanagari += 1
            elif char.isascii() and char.isalpha():
                latin += 1
    total = devanagari + latin
    return 1.0 if total == 0 else devanagari / total


# --------------------------------------------------------------------------- orchestration


def apply_anomaly_guard(doc: ExtractedDoc, policy: AcquirePolicy) -> ExtractedDoc:
    """Guard OCR/VLM output; born-digital T0/T1 output is never refused.

    Only T2 blocks are model-generated, so only they are checked for
    decoder loops, length explosions and truncation. A T0/T1 document that
    trips the length diagnostic logs a warning and continues to extraction:
    a long born-digital fee table is evidence, not an anomaly.

    A ``page_truncated`` trip is page-scoped: the affected pages are
    quarantined (their blocks are dropped, the rest of the document is kept and
    recorded) however large a share of the document they are, but the kept
    parse is flagged ``needs_review`` so it is parked for a human and never
    cached or replayed as a clean complete document. Only a document
    with no readable page left goes to T3 with ``ocr_anomaly``. Block-level
    decoder loops still refuse the document outright.
    """
    if doc.ocr_anomaly:
        return doc
    thresholds = policy.anomaly
    if doc.tier not in OCR_TIERS:
        for message in born_digital_length_warnings(
            doc.blocks,
            block_length_multiplier=thresholds.block_length_multiplier,
            min_block_chars=thresholds.min_block_chars,
        ):
            logger.warning("born-digital length diagnostic (not a refusal): %s", message)
        return doc
    report = detect_anomalies(
        doc.blocks,
        tier=doc.tier,
        entropy_ratio_floor=thresholds.entropy_ratio_floor,
        min_block_chars=thresholds.min_block_chars,
        min_page_chars=thresholds.min_page_chars,
        repeated_block_min_occurrences=thresholds.repeated_block_min_occurrences,
        block_chars_cap=thresholds.ocr_block_chars_cap,
        page_chars_cap=thresholds.ocr_page_chars_cap,
        repeated_substring_ratio_floor=thresholds.ocr_repeated_substring_ratio,
        truncated_page_min_chars=thresholds.ocr_truncated_page_min_chars,
        truncated_page_min_pages=thresholds.ocr_truncated_page_min_pages,
        truncated_min_drop_ratio=thresholds.ocr_truncated_page_min_drop_ratio,
        truncated_tail_min_pages=thresholds.ocr_truncated_tail_min_pages,
        page_numbers=tuple(page.page_no for page in doc.pages),
        page_evidence=_page_evidence(doc),
    )
    if report.ocr_anomaly:
        if all(trip.guard == "page_truncated" for trip in report.trips):
            quarantined = _quarantine_truncated_pages(doc, report, policy)
            if quarantined is not None:
                return quarantined
        return replace(
            doc,
            ocr_anomaly=True,
            anomaly_reasons=report.reasons,
            anomalous_pages=report.pages,
            guard_trips=report.trips,
            needs_review=True,
            tier="T3",
        )
    return doc


def _page_evidence(doc: ExtractedDoc) -> dict[int, PageEvidence]:
    """Per-page engine counts from ``engine_meta`` (empty when not reported)."""
    meta = doc.engine_meta or {}
    rows = meta.get("pages") or []
    evidence: dict[int, PageEvidence] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        page_no = _int_or_none(row.get("page") or row.get("page_no"))
        if not page_no:
            continue
        evidence[page_no] = PageEvidence(
            page_no=page_no,
            boxes_raw=_int_or_none(row.get("boxes_raw")),
            boxes_kept=_int_or_none(row.get("boxes")),
            dropped_low_confidence=_int_or_none(row.get("dropped_low_confidence")),
            blank=bool(row["blank"]) if "blank" in row and row["blank"] is not None else None,
        )
    return evidence


def _int_or_none(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _quarantine_truncated_pages(
    doc: ExtractedDoc, report: AnomalyReport, policy: AcquirePolicy
) -> ExtractedDoc | None:
    """Drop the tripped pages' blocks and keep the document, or ``None``.

    A page-level truncation is a decode limit on that page: the remaining
    pages are kept and recorded, and the share is only recorded, never a
    cutoff. The kept parse is flagged ``needs_review`` (invariant: a
    truncated document must never replay flag-clean): the cache refuses
    ``needs_review`` parses, so no later run can mistake the surviving pages
    for a complete document. ``None`` means the document is genuinely
    unusable - not one page's worth of readable text survived - and the
    caller parks it in T3 with the full record.
    """
    flagged = sorted({trip.page_no for trip in report.page_trips if trip.page_no is not None})
    known_pages = {page.page_no for page in (doc.pages or doc.page_map)} | set(flagged)
    total_pages = len(known_pages) or 1
    if not flagged:
        return None
    share = len(flagged) / total_pages
    quarantined = set(flagged)
    kept = tuple(block for block in doc.blocks if block.page_no not in quarantined)
    canonical = build_canonical(kept, doc.pages, outline_policy=_outline_policy(policy))
    # No page's worth of readable text survived: the document is unusable, not
    # merely missing some pages, so it goes to the human queue.
    if len(canonical.text.strip()) < int(policy.anomaly.ocr_truncated_page_min_chars):
        return None
    note = (
        f"page_truncated: quarantined {len(flagged)} of {total_pages} pages "
        f"({share:.1%}) with their measured limits; document continues with "
        f"{total_pages - len(flagged)} pages"
    )
    return replace(
        doc,
        text=canonical.text,
        page_map=[
            PageSpan(page=page.page_no, char_start=page.char_start, char_end=page.char_end)
            for page in canonical.pages
        ],
        canonical=canonical,
        pages=canonical.pages,
        blocks=kept,
        anomaly_reasons=report.reasons,
        anomalous_pages=tuple(flagged),
        guard_trips=report.trips,
        needs_review=True,
        review_detail=note,
        notes=doc.notes + (note,),
    )


def finalize_t0(base: ExtractedDoc, *, policy: AcquirePolicy) -> ExtractedDoc:
    """The final T0 result: legacy-font audit on an un-escalated T0 parse.

    ``run_tiers`` returns exactly this for a T0 decision (``_escalate`` hands
    ``base`` back unchanged), so a caller that already probed T0 can reproduce
    the parse it will need later without reading the document a second time.
    """
    return _record_legacy_font(base, base, policy)


def run_tiers(
    data: bytes,
    *,
    policy: AcquirePolicy | None = None,
    t0: Any = None,
    t1: Any = None,
    t2: Any = None,
    legacy_probe: Any = None,
) -> ExtractedDoc:
    """Probe with T0, escalate only for a documented reason, park loudly on failure."""
    policy = policy or AcquirePolicy.load()
    base = apply_anomaly_guard((t0 or t0_extract)(data), policy)
    result = _escalate(data, base, policy=policy, t1=t1, t2=t2, legacy_probe=legacy_probe)
    return _record_legacy_font(result, base, policy)


def _union_loss_pages(*groups: tuple[int, ...]) -> tuple[int, ...]:
    """Sorted union of producer-side page-loss groups (deduplicated)."""
    return tuple(sorted({page for group in groups for page in group}))


def _escalate(
    data: bytes,
    base: ExtractedDoc,
    *,
    policy: AcquirePolicy,
    t1: Any,
    t2: Any,
    legacy_probe: Any,
) -> ExtractedDoc:
    if base.ocr_anomaly:
        # Before ``loss_pages`` exists: stamp this probe's loss directly, so
        # a refused T0 parse still records its image-only pages.
        return _stamp_page_loss(base, probe(base, policy).image_only_pages)
    base_profile = probe(base, policy)
    decision = plan_tiers(base_profile, policy)
    if decision.tier == "T0":
        return _stamp_page_loss(base, base_profile.image_only_pages)
    # Producer-side page loss (image-only pages in the source probe), stamped
    # onto every parse this dispatch returns so the loss is provenance,
    # never a silent absence. A T1 result's own empty pages are unioned
    # with it below, never substituted for it.
    loss_pages: tuple[int, ...] = base_profile.image_only_pages

    t1_note: str | None = None
    result: ExtractedDoc | None = None
    if decision.tier == "T1":
        try:
            result = (t1 or t1_extract)(data)
        except AcquisitionFailed:
            # A resource failure is not a "use the flat text instead" signal.
            # Re-raise so orchestration marks the document and the run failed.
            raise
        except ArtifactsUnavailable as exc:
            # Offline with no local layout/table artifacts. A scan has a next
            # tier that needs no Docling artifacts (T2/RapidOCR), so try it
            # before parking the document; a born-digital table/layout question
            # is not answered by T0's flat text, so that still goes to T3.
            if not _scan_needs_ocr(base, policy):
                return _stamp_page_loss(
                    replace(
                        base,
                        tier="T3",
                        fallback_from="T1",
                        needs_review=True,
                        review_reason=ARTIFACTS_UNAVAILABLE_OFFLINE,
                        notes=base.notes + (f"T1 unavailable offline: {exc}",),
                    ),
                    loss_pages,
                )
            decision = TierDecision("T2", decision.reasons + ("t1_artifacts_unavailable",))
            t1_note = f"T1 unavailable offline: {exc}"
        except TierUnavailable as exc:
            if not _scan_needs_ocr(base, policy):
                return _fallback(base, "T1", exc, policy, loss_pages=loss_pages)
            decision = TierDecision("T2", decision.reasons + ("t1_unavailable",))
            t1_note = f"T1 unavailable: {exc}"
        if decision.tier != "T2":
            result = apply_anomaly_guard(result, policy)
            if result.ocr_anomaly or result.needs_review:
                return _stamp_page_loss(
                    result,
                    _union_loss_pages(loss_pages, probe(result, policy).image_only_pages),
                )
            escalated_profile = probe(result, policy)
            escalated = plan_tiers(escalated_profile, policy)
            escalated_reasons = set(escalated.reasons)
            # Mixed-page escalation judges genuine T1 output only: a T2
            # parse's empty pages are the OCR engine's own blank-page
            # evidence, not Docling page loss.
            mixed_t1 = "mixed_image_only_pages" in escalated_reasons and result.tier == "T1"
            if escalated.tier == "T2" and (
                escalated_reasons
                & {
                    "devanagari",
                    "legacy_font_indic",
                    "low_table_confidence",
                }
                or mixed_t1
            ):
                # Docling (do_ocr is off — see _docling_converter) returned
                # no blocks for some pages: those pages are image-only and
                # only the OCR tier can read them.
                decision = TierDecision("T2", decision.reasons + escalated.reasons)
                loss_pages = _union_loss_pages(loss_pages, escalated_profile.image_only_pages)
            elif result.is_empty:
                # Docling read no usable text from a scan (or only a page-break
                # whitespace layer): the document is image-only, so OCR is the
                # only tier that can answer. Never hand an empty T1 result to the
                # claim-extraction LLM.
                decision = TierDecision(
                    "T2", decision.reasons + tuple(escalated.reasons or ("empty_t1_output",))
                )
                loss_pages = _union_loss_pages(loss_pages, escalated_profile.image_only_pages)
            else:
                return _stamp_page_loss(
                    result,
                    _union_loss_pages(loss_pages, escalated_profile.image_only_pages),
                )

    # Pre-OCR legacy-font probe: when the text layer looks legacy-font Indic,
    # a cheap font/encoding pass decides whether every readable glyph comes
    # from a legacy font. If so the document is parked now with the same
    # reason the post-OCR path uses - never converted page by page first.
    probe_source = result if result is not None else base
    probed, probe_note = _legacy_probe_before_t2(
        data, probe_source, policy=policy, legacy_probe=legacy_probe
    )
    if probed is not None and probed.parks:
        return _stamp_page_loss(
            replace(
                base,
                tier="T3",
                needs_review=True,
                review_reason=LEGACY_FONT_UNDECODABLE,
                review_detail=probed.detail,
                legacy_font_indic=True,
                legacy_font_probe=probed.as_dict(),
                notes=base.notes
                + (
                    probe_note or "",
                    "legacy-font-only text layer: parked before conversion",
                ),
            ),
            loss_pages,
        )
    # The probe did not park, but the text layer still carries the legacy
    # fingerprint: decode a few spread pages and apply the SAME post-OCR
    # refusal decision to the sample before converting the whole document.
    # A heuristic-only park is not calibratable (decodable documents carry
    # fingerprints as strong as the parked ones), so the sample measures the
    # decode instead of guessing it.
    sample_park, sample_info, sample_note = _legacy_sample_before_t2(
        data,
        base,
        policy=policy,
        t2=t2,
        probed=probed,
    )
    if sample_park is not None:
        return _stamp_page_loss(sample_park, loss_pages)

    # Probe-veto downgrade (measured on docs 200/204): the text layer's
    # fonts are Unicode and the OCR sample decoded clean — the rendered
    # glyphs are ordinary readable text, so the legacy fingerprint on the
    # text layer was a heuristic false positive (glued punctuation in
    # English). Accept the native text layer (T0) instead of burning a
    # full-document OCR over every page. The sample is the evidence, never
    # the probe alone: a mixed/Devanagari probe, a sample still carrying
    # the fingerprint, or a sample with Devanagari all keep the full OCR
    # path (a Devanagari decode means the rendered glyphs are NOT what the
    # text layer says, so OCR is still the only faithful reader).
    downgrade = _native_text_downgrade(probed, sample_info, policy)
    if downgrade is not None and probed is not None and sample_info is not None:
        probe_record = {
            **probed.as_dict(),
            "sample": {**sample_info, "downgrade": downgrade},
            "downgrade": downgrade,
        }
        return _stamp_page_loss(
            replace(
                base,
                tier="T0",
                legacy_font_indic=True,
                legacy_font_probe=probe_record,
                notes=base.notes
                + tuple(note for note in (probe_note, sample_note) if note)
                + (
                    f"legacy_font_downgrade: {downgrade} "
                    "(Unicode text layer + clean decoded sample; native text accepted, "
                    "full OCR skipped)",
                ),
            ),
            loss_pages,
        )

    try:
        result = (t2 or t2_extract)(data)
    except AcquisitionFailed:
        # A budget abort (D18) or a device failure is not a "use the flat text
        # instead" signal: no partial claims, the document is parked with the
        # stable reason and the run continues with the next document.
        raise
    except TierUnavailable as exc:
        return _fallback(base, "T2", exc, policy, loss_pages=loss_pages)
    probe_record: dict[str, Any] | None = None
    if probed is not None:
        probe_record = dict(probed.as_dict())
        if sample_info is not None:
            probe_record["sample"] = sample_info
    if probe_note or sample_note:
        result = replace(
            result,
            notes=result.notes + tuple(note for note in (probe_note, sample_note) if note),
            legacy_font_probe=probe_record,
        )
    if t1_note:
        result = replace(result, notes=result.notes + (t1_note,))
    result = _stamp_page_loss(result, loss_pages)
    result = apply_anomaly_guard(result, policy)
    if result.ocr_anomaly or result.needs_review:
        return result

    devanagari_chars, devanagari_share = _devanagari_evidence(result.text)
    if (
        devanagari_chars >= policy.indic_self_check_min_chars
        and devanagari_share >= policy.devanagari_min_share
    ):
        # The document is actually Devanagari-bearing. An English transcript
        # with a couple of stray glyphs never reaches the self-check.
        ratio = indic_self_check(result.text, min_line_chars=policy.indic_self_check_min_line_chars)
        if ratio < policy.indic_self_check_min_ratio:
            # No automatic second engine (invariant 12): the configured T2
            # engine (backends.T2.backend, the single registry reader) is
            # the pinned reader for this document's shape. A failed
            # self-check means that engine's transcript is mojibake, so the
            # document parks for review with the measured ratio — running a
            # second engine "just in case" kept a second engine alive on a
            # guess. Choosing a different configured engine is an operator
            # config change (FMD_T2_BACKEND), measured via the deferred GPU
            # sweep (scripts/ocr_validate.py --ground-truth), never a
            # runtime switch.
            detail = (
                f"T2 Indic self-check {ratio:.3f} < {policy.indic_self_check_min_ratio:g} "
                f"on Devanagari-bearing output from configured engine "
                f"{t2_backend(policy)!r} ({result.tool}); parked for review, "
                "no automatic engine switch (invariant 12)"
            )
            return replace(
                result,
                tier="T3",
                needs_review=True,
                review_reason=INDIC_SELF_CHECK_FAILED,
                review_detail=detail,
                notes=result.notes + (detail,),
            )
    return result


def _legacy_probe_before_t2(
    data: bytes,
    source: ExtractedDoc,
    *,
    policy: AcquirePolicy,
    legacy_probe: Any,
) -> tuple[LegacyFontProbe | None, str | None]:
    """Run the font/encoding probe before an OCR conversion, if it applies.

    Only a text layer that already carries the legacy-font fingerprint is
    probed: an image-only scan has no fonts to judge and OCR is its only
    reader. The probe is a measurement, never a gate that can fail a document:
    when it cannot run (pdfium missing, malformed bytes) the reason is recorded
    and the ordinary conversion path continues - a document is never parked on
    an unmeasured verdict. ``legacy_probe`` injects the probe in tests.
    """
    if not policy.legacy_font_probe:
        return None, None
    if detect_legacy_font_indic(source.text, min_score=policy.legacy_indic_min_score) is None:
        return None, None
    probe = legacy_probe or probe_legacy_fonts
    try:
        measured = probe(data, policy=policy)
    except Exception as exc:  # pdfium error types vary by version; never park on a failed probe
        logger.warning("legacy-font probe unavailable: %s", exc)
        return None, f"legacy_font_probe: unavailable ({type(exc).__name__}: {exc})"
    return measured, f"legacy_font_probe: {measured.summary()}"


def _legacy_sample_before_t2(
    data: bytes,
    base: ExtractedDoc,
    *,
    policy: AcquirePolicy,
    t2: Any,
    probed: LegacyFontProbe | None,
) -> tuple[ExtractedDoc | None, dict[str, Any] | None, str | None]:
    """Decode a few spread pages and apply the same refusal decision to them.

    The font probe cannot see a document whose fonts are ordinary Unicode but
    whose text layer is legacy-font mojibake, and the Indic heuristic alone
    cannot decide it either: measured over the stored parse corpus, documents
    that OCR decoded carry pre-OCR fingerprints as strong as the parked ones
    (score up to 31, 1,603 glued punctuation) and the font probe would already
    park three documents whose OCR produced Devanagari. So the pre-OCR refusal
    is measured, not guessed: OCR ``legacy_font_sample_pages`` pages spread over
    the text-bearing ones and let :func:`_record_legacy_font` - the exact
    post-OCR decision - judge the sample.

    Only a sample that still carries the fingerprint with no Devanagari parks.
    A sample that cannot run, comes back empty or anomalous, or decodes never
    parks: a late park is acceptable, a wrongly parked document is not.
    """
    if not policy.legacy_font_sample or probed is None or not probed.sample_pages:
        return None, None, None
    if len(probed.sample_pages) >= probed.pages:
        # Nothing to save: the sample would be the whole document.
        return None, None, None
    pages = list(probed.sample_pages)
    try:
        sample_data = slice_pdf_pages(data, [page - 1 for page in pages])
    except Exception as exc:  # pdfium error types vary by version; never park on a failed sample
        logger.warning("legacy-font sample unavailable: %s", exc)
        return None, None, f"legacy_font_sample: unavailable ({type(exc).__name__}: {exc})"
    try:
        sample = (t2 or t2_extract)(sample_data)
    except AcquisitionFailed:
        # A budget abort or device failure is the same condition the full
        # conversion would hit; keep the D18 semantics, never a silent park.
        raise
    except TierUnavailable as exc:
        # The full path will hit the same unavailability and record its own
        # fallback. A sample never turns it into a park.
        return None, None, f"legacy_font_sample: unavailable ({exc})"
    sample = apply_anomaly_guard(sample, policy)
    evidence = legacy_indic_evidence(sample.text)
    info: dict[str, Any] = {
        "pages": pages,
        "verdict": "undecodable",
        "score": evidence.score,
        "glued_punctuation": evidence.glued_punctuation,
        "ligatures": evidence.ligatures,
        "devanagari_chars": _devanagari_evidence(sample.text)[0],
    }
    if sample.is_empty or sample.needs_review or sample.ocr_anomaly:
        info["verdict"] = "no_verdict"
        return (
            None,
            info,
            (f"legacy_font_sample: pages {pages} gave no verdict (empty or anomalous sample)"),
        )
    checked = _record_legacy_font(sample, base, policy)
    if checked.needs_review and checked.review_reason == LEGACY_FONT_UNDECODABLE:
        detail = (
            f"legacy_font_sample: pages {pages} still legacy-font Hindi after "
            f"{sample.tier} ({sample.tool}); {evidence.summary()}"
        )
        parked = replace(
            checked,
            # The refusal is for the whole document: carry the document's page
            # geometry (the sample's 3 pages would understate what is parked).
            pages=base.pages or checked.pages,
            page_map=base.page_map or checked.page_map,
            review_detail=detail,
            legacy_font_probe={**probed.as_dict(), "sample": info},
            notes=checked.notes
            + (
                f"legacy_font_sample: pages {pages} {evidence.summary()}",
                "legacy-font Hindi could not be decoded from the sample; "
                "parked before full conversion",
            ),
        )
        parked = _stamp_page_loss(parked, base.image_only_pages)
        return parked, info, f"legacy_font_sample: undecodable ({evidence.summary()})"
    info["verdict"] = "decoded"
    return None, info, f"legacy_font_sample: pages {pages} decoded ({evidence.summary()})"


def _native_text_downgrade(
    probed: LegacyFontProbe | None,
    sample_info: dict[str, Any] | None,
    policy: AcquirePolicy,
) -> str | None:
    """Short downgrade code when the native text layer may be accepted, else None.

    All of the measured evidence must agree (the sample is the evidence,
    never the probe alone):

    * the font probe verdict is ``unicode_text_layer`` with no Devanagari
      in the text layer (a ``mixed`` or Devanagari-bearing probe never
      downgrades);
    * the OCR sample verdict is ``decoded``;
    * the sample shows no legacy fingerprint: its legacy score is below
      the same routing threshold (``legacy_indic_min_score``) and it
      carries zero Devanagari chars (a Devanagari decode means the
      rendered glyphs differ from the text layer, so OCR stays).
    """
    if probed is None or sample_info is None:
        return None
    if probed.verdict != UNICODE_TEXT_LAYER or probed.devanagari_chars:
        return None
    if sample_info.get("verdict") != "decoded":
        return None
    if int(sample_info.get("devanagari_chars") or 0):
        return None
    score = sample_info.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    if score >= policy.legacy_indic_min_score:
        return None
    return NATIVE_DOWNGRADE_UNICODE_CLEAN_SAMPLE


def _record_legacy_font(
    result: ExtractedDoc,
    base: ExtractedDoc,
    policy: AcquirePolicy,
) -> ExtractedDoc:
    """Record legacy-font Indic evidence; refuse a still-undecodable transcript.

    The text layer of a legacy-font Hindi PDF is Latin mojibake (Kruti Dev /
    Chanakya), so no amount of Unicode normalisation makes it evidence. The
    fingerprint is recorded on the parse and, when every tier still returns it,
    the document goes to the human queue with ``legacy_font_undecodable``
    instead of feeding mojibake to the extraction LLM. When OCR/vision decoded
    the rendered page into real Devanagari the result is kept (the remaining
    markers are mixed-script leftovers, not a failed decode).

    A probe-veto downgrade (see :func:`_native_text_downgrade`) has already
    measured — probe verdict plus a clean decoded sample — that the native
    text is readable: returning it here unchanged is the downgrade's whole
    point, and re-deriving the park from the same text-layer fingerprint
    the sample just vetoed would undo it.
    """
    probe_record = result.legacy_font_probe or {}
    sample_record = probe_record.get("sample") or {}
    if probe_record.get("downgrade") or sample_record.get("downgrade"):
        return result
    evidence = detect_legacy_font_indic(base.text, min_score=policy.legacy_indic_min_score)
    if evidence is None:
        return result
    note = (
        "legacy_font_indic: text layer is legacy-font Hindi (non-Unicode Indic; "
        f"{evidence.summary()})"
    )
    result = replace(result, legacy_font_indic=True, notes=result.notes + (note,))
    remaining = detect_legacy_font_indic(result.text, min_score=policy.legacy_indic_min_score)
    if result.needs_review:
        return result
    if remaining is None and not result.is_empty:
        return result
    if _devanagari_is_routing_evidence(probe(result, policy), policy):
        return result
    detail = remaining.summary() if remaining is not None else "empty transcript"
    return replace(
        result,
        tier="T3",
        needs_review=True,
        review_reason=LEGACY_FONT_UNDECODABLE,
        review_detail=(
            f"legacy-font Hindi could not be decoded by {result.tier} "
            f"({result.tool}); still {detail}"
        ),
        notes=result.notes + ("legacy-font Hindi could not be decoded; routed to human review",),
    )


def _stamp_page_loss(doc: ExtractedDoc, image_only_pages: tuple[int, ...]) -> ExtractedDoc:
    """Record producer-side page-loss pages on a parse (union, idempotent)."""
    unioned = _union_loss_pages(doc.image_only_pages, tuple(image_only_pages))
    if unioned == tuple(doc.image_only_pages):
        return doc
    return replace(doc, image_only_pages=unioned)


def _scan_needs_ocr(base: ExtractedDoc, policy: AcquirePolicy) -> bool:
    """True when T0 has no text layer worth trusting (a scan, not a table doc).

    A table-like/sparse born-digital layer is still evidence: only an image-only
    page, or sparse *unstructured* text (page numbers), is treated as a scan.
    """
    profile = probe(base, policy)
    if profile.image_only:
        return True
    return profile.chars_per_page < policy.min_chars_per_page and not profile.tables_detected


def _fallback(
    base: ExtractedDoc,
    tier: str,
    exc: Exception,
    policy: AcquirePolicy,
    loss_pages: tuple[int, ...] | None = None,
) -> ExtractedDoc:
    if base.is_empty:
        raise TierUnavailable(
            f"{tier} was selected but is unavailable ({exc}); T0 also produced no "
            "text, so this document cannot be extracted on this host."
        ) from exc
    # Producer-side page loss threaded from the dispatcher (base probe unioned
    # with any escalated tier's empty pages) replaces re-probing ``base`` here:
    # a T1-empty-page escalation records pages the T0 probe never saw, and
    # re-probing base would silently drop them from the parked parse.
    image_pages = (
        _union_loss_pages(base.image_only_pages, loss_pages)
        if loss_pages is not None
        else probe(base, policy).image_only_pages
    )
    page_loss = f"; image-only pages with no text layer: {list(image_pages)}" if image_pages else ""
    if tier in OCR_TIERS and _scan_needs_ocr(base, policy):
        # A near-empty layer on a scan is page furniture, not evidence. Falling
        # back to it would hand a 26-character "document" to the text LLM.
        return replace(
            _stamp_page_loss(base, image_pages),
            tier="T3",
            fallback_from=tier,
            needs_review=True,
            review_reason=OCR_UNAVAILABLE_SPARSE_SCAN,
            review_detail=f"{tier} unavailable: {exc}{page_loss}",
            notes=base.notes
            + (f"{tier} unavailable: {exc}", "sparse scan: T0 text is not evidence"),
        )
    # Non-scan tier unavailability is an honest failure, never a flat T0
    # substitution (invariant 12): the selected tier was needed because the
    # T0 layer could not answer the question (layout, tables, OCR), so
    # handing T0's text to extraction as if it were the tier's parse would
    # publish claims from a tier that never read the document properly.
    # Park the document for review with the stable reason instead.
    detail = f"{tier} unavailable: {exc}{page_loss}"
    return replace(
        _stamp_page_loss(base, image_pages),
        tier="T3",
        fallback_from=tier,
        needs_review=True,
        review_reason=TIER_UNAVAILABLE,
        review_detail=detail,
        notes=base.notes + (detail,),
    )


# --------------------------------------------------------------------------- helpers


def _write_temp(data: bytes) -> Path:
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
        handle.write(data)
        handle.flush()
        return Path(handle.name)


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


__all__ = [
    "ARTIFACTS_UNAVAILABLE_OFFLINE",
    "INDIC_SELF_CHECK_FAILED",
    "TIER_UNAVAILABLE",
    "LEGACY_FONT_UNDECODABLE",
    "T2_BACKENDS",
    "AcquirePolicy",
    "OCRBackend",
    "TierDecision",
    "TierPolicy",
    "apply_anomaly_guard",
    "docling_artifacts_path",
    "docling_device",
    "indic_self_check",
    "offline_enabled",
    "plan_tiers",
    "probe",
    "run_tiers",
    "select_tier",
    "t0_extract",
    "t1_extract",
    "t2_backend",
    "t2_extract",
]
