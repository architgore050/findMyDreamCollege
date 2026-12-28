"""RapidOCR (PP-OCR) backend — the T2 engine of record, in-process.

RapidOCR is the *runner*, not the model: an ONNX-runtime wrapper around
PaddleOCR PP-OCR detection + recognition graphs. The models it loads here are
pinned in ``config/acquire.yaml`` (``backends.T2.models``), sourced once from
ModelScope ``RapidAI/RapidOCR@v3.10.0``:

* det ``PP-OCRv6_det_small.onnx`` (bundled with the runner wheel);
* rec ``devanagari_PP-OCRv5_rec_mobile.onnx`` — sha256 ``d6f0a906…52c91e`` —
  with ``ppocrv5_devanagari_dict.txt``. Devanagari is a first-class LangRec
  value in the runner (``LangRec.DEVANAGARI``), not a transliteration trick.

Why this over a VLM: purpose-built detection+recognition is orders of
magnitude cheaper per page than a vision-language model. A VLM over a
200-page scan is exactly what stalled the corpus (D18). Qwen3-VL stays fully
wired and selectable — the Devanagari fallback and an alternate T2 backend —
and the PP-OCRv5-vs-Qwen preference is PROVISIONAL UNTIL MEASURED
(``scripts/ocr_validate.py --ground-truth`` decides; rule in the runbook §3.8).

Measured on the reference host (RTX 5080 Laptop, 16 GB):

* **CUDA is the only allowed device.** With llama-server resident the card is
  short on VRAM; the answer is a smaller batch (or the pipeline's GPU window
  that stops the server), never a CPU run. ONNX Runtime sessions are built with
  ``CUDAExecutionProvider`` and nothing else; a missing CUDA provider, an
  unmeasurable card or free VRAM below the configured floor fails the run with
  ``acquisition_failed:<reason>`` (AGENTS.md invariant 11). An explicit ``cpu``
  device is rejected by name, not honoured as a "legitimate default". The
  requested device is not evidence: after the sessions are built, every node's
  recorded EP assignment is verified (``onnx_sessions`` in ``engine_meta``).
  Any node assigned outside the CUDA EP fails, except the shape-metadata ops
  ONNX Runtime itself places on the CPU EP (approved in the CPU-exceptions
  census and counted in the report).

Defects are handled, not hidden (all recorded per page in ``engine_meta``):

* boxes below the configured confidence floor are **dropped and counted**;
* virama/conjunct sequences are error-prone (शक्ति→शक्ि, विश्व→विश्ष): pages
  carrying conjuncts at low confidence get a ``conjunct_risk`` flag;
* Devanagari digits (०१२३) are untested in our corpus — when detected they
  are normalised to ASCII and the count is logged and recorded, never assumed.

Every scanned page records the engine, runner version, model ids and block
granularity in the payload (``engine_meta``), so a mixed-engine corpus stays
reproducible. ``max_seconds`` is the **only** conversion budget: there is no
page cap. Because the PDF's page count is known before any raster or OCR work,
a document whose page estimate cannot finish inside the budget is refused up
front (``acquisition_budget_exceeded``, with pages, estimate and the
measurement basis in the reason) instead of being cut off at page N with all
work lost; a document that starts runs fully. The estimate is measured from
recorded conversions per engine/device (``fmd.acquire.page_rate``), never a
hardcoded guess, and the registry value is only the no-history fallback. No
partial claims are published.

Tests never import onnxruntime or download models: the runner, the device
probe and the clock are injectable.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import logging
import math
import re
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fmd.acquire.errors import (
    ACQUISITION_BUDGET_EXCEEDED,
    ACQUISITION_FAILED_PREFIX,
    AcquisitionFailed,
    TierUnavailable,
)
from fmd.acquire.page_rate import measure_page_rate

logger = logging.getLogger(__name__)

#: Engine name recorded on every claim qualifier / payload (never a version).
ENGINE_NAME = "rapidocr"
#: Stable review/failure codes (never prose).
NO_TEXT_LAYER = "no_text_layer"
CUDA_UNAVAILABLE_NO_PROVIDER = "cuda_unavailable_no_provider"
CUDA_UNAVAILABLE_VRAM = "cuda_unavailable_vram"
CUDA_PROBE_FAILED = "cuda_probe_failed"
#: The built session could not prove where its nodes run (never a silent pass).
CUDA_SESSION_UNVERIFIABLE = "cuda_session_unverifiable"
#: A node was assigned to a non-CUDA execution provider (invariant 11).
CUDA_SESSION_CPU_NODES = "cuda_session_cpu_nodes"
#: Runner install pinned here and in infra/ocr/requirements.txt; the message
#: below is what a missing install names, so the fix is copy-pasteable.
INSTALL_COMMAND = 'uv pip install "rapidocr>=3.10" "onnxruntime-gpu>=1.32"'
#: One-time model prefetch (ModelScope RapidAI/RapidOCR@v3.10.0, sha256-checked).
PREFETCH_COMMAND = "uv run python scripts/ocr_validate.py --prefetch"

#: Devanagari block (U+0900–U+097F): the script class used for routing and for
#: the conjunct-risk heuristic. Mirrors ``fmd.acquire.tiers._DEVANAGARI``.
DEVANAGARI_RANGE = range(0x0900, 0x0980)
#: Devanagari digits U+0966–U+096F → ASCII. Normalisation is measured and
#: logged, never silent: the corpus does not yet cover digit-heavy scans.
_DEVANAGARI_DIGIT_MAP = str.maketrans("०१२३४५६७८९", "0123456789")
#: Consonant + virama + consonant: a conjunct cluster. Recognition drops or
#: mangles the virama on these (measured: शक्ति→शक्ि, विश्व→विश्ष).
_CONJUNCT_RE = re.compile(r"[\u0915-\u0939]\u094D[\u0915-\u0939]")
#: LangRec values this backend accepts. Devanagari is first-class in the
#: runner's own enum (``LangRec.DEVANAGARI``); Latin is the alternate.
LANG_REC_VALUES = ("devanagari", "latin")
#: First-party LangRec values, for the model manifest check.
LANG_REC_DEVANAGARI = "devanagari"

_TRUTHY = {"1", "true", "yes", "on"}
#: The only allowed compute device family (``cuda`` / ``cuda:N``). CPU is not a
#: fallback path; it is forbidden (AGENTS.md invariant 11).
_DEVICES = {"cuda"}
#: Execution providers a model session may be built with. The CPU provider is
#: deliberately absent: ONNX Runtime's CPU EP is a fallback, not a compute plan.
CUDA_PROVIDER = "CUDAExecutionProvider"
#: ONNX Runtime session config key: record which EP every subgraph/node was
#: assigned to, so the post-build check can report the assignment.
RECORD_EP_GRAPH_ASSIGNMENT = "session.record_ep_graph_assignment_info"
#: The implicit default provider ONNX Runtime always registers; it is not in
#: the requested provider list and must carry no compute nodes.
CPU_PROVIDER = "CPUExecutionProvider"
#: Op types ONNX Runtime itself places on the CPU EP for shape massaging
#: (metadata arithmetic over int64 shape tensors, not model compute). This is
#: the approved invariant-11 exception recorded in
#: ``docs/product-development-cycle/decisions/cpu-exceptions.md``; anything
#: else assigned to the CPU EP fails the session. Deliberately excludes real
#: compute/arithmetic ops (Conv, MatMul, Mul, Add, …) so a compute node cannot
#: hide behind this list.
SHAPE_METADATA_OPS = frozenset(
    {
        "Cast",
        "Concat",
        "ConstantOfShape",
        "Gather",
        "Range",
        "ReduceProd",
        "Reshape",
        "Shape",
        "Slice",
        "Squeeze",
        "Unsqueeze",
    }
)
#: The runner components that own an ONNX Runtime session, in report order.
_SESSION_COMPONENTS = (("det", "text_det"), ("rec", "text_rec"), ("cls", "text_cls"))
_NVIDIA_SMI = (
    "nvidia-smi",
    "--query-gpu=memory.free",
    "--format=csv,noheader,nounits",
)


def has_devanagari(text: str) -> bool:
    """Does ``text`` contain any Devanagari codepoint?"""
    return any(ord(char) in DEVANAGARI_RANGE for char in text)


def is_devanagari_majority(text: str) -> bool:
    """Is a recognised box's text predominantly Devanagari?

    Used only to pick the confidence floor: a box that the rec model read as
    Devanagari gets the Devanagari floor, a Latin box (or one with a single
    stray glyph) keeps the global floor. Ties go to Devanagari because the
    script is the under-produced one.
    """
    devanagari = sum(1 for char in text if ord(char) in DEVANAGARI_RANGE)
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    return devanagari > 0 and devanagari >= latin


def normalise_devanagari_digits(text: str) -> tuple[str, int]:
    """Devanagari digits → ASCII, with the number of replacements.

    Our corpus does not yet cover digit-heavy Devanagari scans, so digits are
    normalised (downstream numeric parsers are ASCII-only) and *logged* — the
    raw count travels on the page row so a reviewer can see it happened.
    """
    if not any(0x0966 <= ord(char) <= 0x096F for char in text):
        return text, 0
    normalised = text.translate(_DEVANAGARI_DIGIT_MAP)
    replaced = sum(1 for char in text if 0x0966 <= ord(char) <= 0x096F)
    return normalised, replaced


def conjunct_risk(text: str, *, low_confidence: bool) -> bool:
    """True when the page carries conjunct clusters at low confidence.

    ``low_confidence`` means the page dropped at least one box under the
    confidence floor or its mean box score sits under the configured
    ``conjunct_risk_score_max``. A crisp high-confidence page with conjuncts
    is *not* flagged; a low-confidence page with conjuncts is where the
    measured शक्ति→शक्ि / विश्व→विश्ष errors live.
    """
    return bool(_CONJUNCT_RE.search(text)) and low_confidence


def vram_free_gib() -> float | None:
    """Free VRAM of GPU 0 in GiB, or ``None`` when it cannot be measured.

    Reads ``nvidia-smi`` (the same source the operator uses); a missing binary
    or a driver error returns ``None`` and the caller treats the card as
    unusable — a card we cannot measure is not a card we can budget.
    """
    try:
        raw = subprocess.run(  # noqa: S603 — fixed argv, no shell
            _NVIDIA_SMI,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("vram probe: nvidia-smi unavailable: %s", exc)
        return None
    first = raw.splitlines()[0].strip() if raw else ""
    try:
        return float(first) / 1024.0
    except ValueError as exc:
        logger.warning("vram probe: unparseable nvidia-smi output %r: %s", first, exc)
        return None


# --------------------------------------------------------------------------- settings


def _require_cuda_device(device: str) -> str:
    """Normalise a device spec, refusing anything that is not CUDA.

    ``cpu`` and ``auto`` are not "legitimate choices" with a docstring
    exemption: invariant 11 bans CPU model compute, so the only honest answer
    is a named failure that tells the operator to free the GPU or batch smaller.
    """
    value = str(device or "").strip().lower()
    base = value.split(":", 1)[0]
    if base not in _DEVICES:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}invalid_ocr_device",
            f"device {value or device!r} is not an allowed compute device; "
            "invariant 11 requires CUDA (cuda or cuda:N) — free the GPU or "
            "batch smaller, never run the model on CPU",
        )
    return value


@dataclass(frozen=True)
class RapidOCRSettings:
    """The ``backends.T2`` block (models, device, budgets) as pure data.

    Built by :meth:`from_spec` — Python never hardcodes a model id, device or
    budget; ``config/acquire.yaml`` is the registry.
    """

    device: str = "cuda"
    min_free_vram_gib: float = 2.0
    models_root: Path | None = None
    det_model_id: str = ""
    rec_model_id: str = ""
    rec_keys_id: str = ""
    model_source: str = ""
    model_sha256: dict[str, str] = field(default_factory=dict)
    lang_rec: str = LANG_REC_DEVANAGARI
    min_box_confidence: float = 0.7
    #: Separate floor for boxes whose recognised text is Devanagari. The
    #: Devanagari rec model is systematically less confident than Latin on the
    #: same page (doc 62: 1845 boxes dropped at the 0.7 global floor), so the
    #: tradeoff is measured, not assumed: `scripts/ocr_validate.py
    #: --min-box-confidence` sweeps both floors against the real text layer.
    #: ``None`` means "follow the global floor" until that measurement decides.
    min_box_confidence_devanagari: float | None = None
    conjunct_risk_score_max: float = 0.85
    normalise_digits: bool = True
    #: The single conversion budget (seconds per document). There is no page
    #: cap: the page count is checked against this budget before conversion.
    max_seconds: float = 1800.0
    #: Fallback per-page conversion estimate (seconds) for the pre-conversion
    #: check, used only when no recorded conversion exists on this host. The
    #: estimate itself is measured from recorded runs (``fmd.acquire.page_rate``:
    #: p90 of the per-document rate, currently ~0.74 s/page for rapidocr/cuda);
    #: this value is the conservative no-history bound and is documented in
    #: ``config/acquire.yaml`` with the measurement it derives from.
    seconds_per_page: float = 1.0
    dpi: int = 200
    max_side_px: int = 2400

    def __post_init__(self) -> None:
        # No CPU default and no silent device: a settings object that would run
        # the ONNX graphs anywhere but CUDA is invalid by construction.
        _require_cuda_device(self.device)
        if self.min_box_confidence_devanagari is None:
            # Unmeasured: one floor for every script. A configured value is
            # never coerced, so 0.0 (keep everything) stays 0.0.
            object.__setattr__(self, "min_box_confidence_devanagari", self.min_box_confidence)
        if self.lang_rec not in LANG_REC_VALUES:
            raise TierUnavailable(
                f"acquire.yaml: backends.T2.models.lang_rec {self.lang_rec!r} is not one of "
                f"{', '.join(LANG_REC_VALUES)} (LangRec values)"
            )
        if not self.rec_model_id or not self.rec_keys_id:
            raise TierUnavailable(
                "acquire.yaml: backends.T2.models must pin rec_model_id and rec_keys_id "
                f"(Devanagari is a first-class LangRec value; prefetch with {PREFETCH_COMMAND})"
            )
        # A zero/negative budget would silently disable the bound (or the
        # pre-conversion estimate): that is a degraded mode, so it is invalid.
        if self.max_seconds <= 0:
            raise TierUnavailable(
                "acquire.yaml: backends.T2.max_seconds must be > 0 (the single "
                "conversion budget; there is no page cap)"
            )
        if self.seconds_per_page <= 0:
            raise TierUnavailable(
                "acquire.yaml: backends.T2.seconds_per_page must be > 0 (the "
                "pre-conversion estimate would be meaningless)"
            )
        for name, value in (
            ("min_box_confidence", self.min_box_confidence),
            ("min_box_confidence_devanagari", self.min_box_confidence_devanagari),
        ):
            if not 0.0 <= value <= 1.0:
                raise TierUnavailable(
                    f"acquire.yaml: backends.T2.{name} {value!r} is outside [0, 1] "
                    "(a confidence floor is a probability)"
                )

    @classmethod
    def from_spec(cls, spec: Any, env: dict[str, str] | None = None) -> RapidOCRSettings:
        """Parse the ``T2`` backend spec (+ env overrides) into settings."""
        env = dict(env if env is not None else {})
        models = getattr(spec, "models", None) or {}
        raw_device = env.get("FMD_OCR_DEVICE") or getattr(spec, "device", None)
        if raw_device is None or not str(raw_device).strip():
            raise AcquisitionFailed(
                f"{ACQUISITION_FAILED_PREFIX}invalid_ocr_device",
                "no OCR device configured: set FMD_OCR_DEVICE=cuda or "
                "backends.T2.device; cpu/auto are not allowed compute devices "
                "(invariant 11)",
            )
        device = _require_cuda_device(str(raw_device))
        root = str(env.get("FMD_RAPIDOCR_MODELS") or models.get("artifacts_root") or "").strip()
        sha = models.get("sha256") or {}
        min_box_confidence = float(getattr(spec, "min_box_confidence", 0.7) or 0.7)
        return cls(
            device=device,
            min_free_vram_gib=float(getattr(spec, "min_free_vram_gib", 2.0) or 2.0),
            models_root=_models_root(root),
            det_model_id=str(models.get("det", "") or ""),
            rec_model_id=str(models.get("rec", "") or ""),
            rec_keys_id=str(models.get("rec_keys", "") or ""),
            model_source=str(models.get("source", "") or ""),
            model_sha256={str(k): str(v) for k, v in sha.items()} if isinstance(sha, dict) else {},
            lang_rec=str(models.get("lang_rec", LANG_REC_DEVANAGARI) or LANG_REC_DEVANAGARI),
            min_box_confidence=min_box_confidence,
            # Absent => the global floor (no behaviour change until measured).
            min_box_confidence_devanagari=_configured(
                getattr(spec, "min_box_confidence_devanagari", None), min_box_confidence
            ),
            conjunct_risk_score_max=float(getattr(spec, "conjunct_risk_score_max", 0.85) or 0.85),
            normalise_digits=_as_bool(getattr(spec, "normalise_devanagari_digits", True)),
            # 0 is invalid, not "absent": the budget validators must see it, so
            # only a missing key takes the default (no silent coercion).
            max_seconds=_configured(getattr(spec, "max_seconds", None), 1800.0),
            seconds_per_page=_configured(getattr(spec, "seconds_per_page", None), 1.0),
            dpi=int(getattr(spec, "dpi", 200) or 200),
            max_side_px=int(getattr(spec, "max_side_px", 2400) or 2400),
        )


# --------------------------------------------------------------------------- backend


class RapidOCRBackend:
    """In-process PP-OCR (detection + recognition) over the RapidOCR runner.

    ``extract(pdf_bytes)`` renders pages with pypdfium2, runs detection +
    recognition per page, applies the configured confidence floor, and returns
    the shared ``/extract`` payload shape (``pages`` + ``blocks``) plus an
    ``engine_meta`` block. One engine per page, one transcript.
    """

    name = ENGINE_NAME

    def __init__(
        self,
        settings: RapidOCRSettings,
        *,
        runner: Any = None,
        runner_factory: Callable[[RapidOCRSettings, str, dict[str, Path]], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        vram_probe: Callable[[], float | None] | None = None,
    ) -> None:
        self.settings = settings
        self._injected_runner = runner
        self._runner_factory = runner_factory
        self._built_runner: Any = None
        self._clock = clock
        self._vram_probe = vram_probe if vram_probe is not None else vram_free_gib
        self.device: str = settings.device.split(":", 1)[0]
        self.device_reason: str | None = None
        #: Per-session provider/assignment evidence from the built runner. The
        #: requested device is not evidence; this is (empty for injected fakes).
        self.onnx_sessions: list[dict[str, Any]] = []

    # ------------------------------------------------------------- device

    def resolve_device(self) -> tuple[str, str | None]:
        """``(device, reason)``; CUDA is the only allowed compute path.

        A missing CUDA provider, an unmeasurable card, or free VRAM below the
        configured floor raises ``acquisition_failed:<reason>``. There is no
        CPU fallback (AGENTS.md invariant 11): free the GPU or batch smaller.
        An explicit ``cpu`` request is rejected by name in
        :func:`_require_cuda_device` before any provider is inspected.
        """
        device = _require_cuda_device(self.settings.device)
        providers = _onnx_providers()
        if CUDA_PROVIDER not in providers:
            raise AcquisitionFailed(
                f"{ACQUISITION_FAILED_PREFIX}{CUDA_UNAVAILABLE_NO_PROVIDER}",
                f"device {device!r} requested but onnxruntime reports no "
                f"{CUDA_PROVIDER} (available: {providers}); install the CUDA "
                'onnxruntime build (uv pip install "onnxruntime-gpu>=1.32") '
                "— no CPU fallback (invariant 11)",
            )
        free = self._vram_probe()
        if free is None:
            raise AcquisitionFailed(
                f"{ACQUISITION_FAILED_PREFIX}{CUDA_PROBE_FAILED}",
                f"device {device!r} requested but free VRAM could not be measured "
                "(nvidia-smi); fix the probe — no CPU fallback (invariant 11)",
            )
        if free < self.settings.min_free_vram_gib:
            raise AcquisitionFailed(
                f"{ACQUISITION_FAILED_PREFIX}{CUDA_UNAVAILABLE_VRAM}",
                f"device {device!r} requested but {free:.2f} GiB free < "
                f"min_free_vram_gib {self.settings.min_free_vram_gib:g}; free the GPU "
                "or batch smaller — no CPU fallback (invariant 11)",
            )
        return device, None

    # ------------------------------------------------------------- models

    def resolve_models(self) -> dict[str, Path]:
        """Resolve pinned model ids to files, naming the prefetch on absence.

        The det model ships inside the runner wheel; the Devanagari rec model
        and its dictionary are prefetched once from ModelScope
        (RapidAI/RapidOCR@v3.10.0, sha256-pinned). Nothing is downloaded here.
        """
        models: dict[str, Path] = {}
        root = self.settings.models_root
        det = _find_model(self.settings.det_model_id, root, allow_bundled=True)
        if det is None:
            raise TierUnavailable(
                f"models_missing: det model {self.settings.det_model_id!r} not found under "
                f"{str(root) if root else 'FMD_RAPIDOCR_MODELS (unset)'}; it is bundled with "
                f"the runner wheel — install with {INSTALL_COMMAND}"
            )
        models["det"] = det
        for key, model_id in (
            ("rec", self.settings.rec_model_id),
            ("rec_keys", self.settings.rec_keys_id),
        ):
            path = _find_model(model_id, root, allow_bundled=False)
            if path is None:
                source = self.settings.model_source or "ModelScope RapidAI/RapidOCR@v3.10.0"
                raise TierUnavailable(
                    f"models_missing: {key} {model_id!r} not found under "
                    f"{str(root) if root else 'FMD_RAPIDOCR_MODELS (unset)'}; prefetch the "
                    f"pinned Devanagari models once with {PREFETCH_COMMAND} "
                    f"(source: {source})"
                )
            models[key] = path
        return models

    def _runner(self, models: dict[str, Path]) -> Any:
        if self._injected_runner is not None:
            return self._injected_runner
        if self._built_runner is not None:
            return self._built_runner
        try:
            import rapidocr  # noqa: F401 — presence check + version reporting

            del rapidocr
        except ImportError as exc:
            raise TierUnavailable(
                f"engine_not_installed: the RapidOCR runner is not installed ({exc}). "
                f"Install with {INSTALL_COMMAND}"
            ) from exc
        factory = self._runner_factory or build_rapidocr_runner
        self._built_runner = factory(self.settings, self.device, models)
        self.onnx_sessions = list(getattr(self._built_runner, "_fmd_onnx_sessions", []))
        return self._built_runner

    # ------------------------------------------------------------- extract

    def extract(self, data: bytes) -> dict[str, Any]:
        """PDF bytes → the shared OCR payload with engine metadata."""
        # Raises ``acquisition_failed:<reason>`` when a cuda request cannot be
        # honoured — never a silent CPU downgrade (invariant 11).
        self.device, self.device_reason = self.resolve_device()
        models = self.resolve_models()
        # Fail EARLY: the page count is known before any raster, model load or
        # OCR work, so a document that cannot finish inside max_seconds is
        # refused here with pages, estimate and the measurement basis in the
        # reason. The per-page rate is measured from recorded conversions for
        # this engine/device; the registry value is only the no-history
        # fallback. A late abort at page N loses every converted page (D18);
        # max_seconds is the only conversion budget, so a document that passes
        # runs fully.
        page_count = _pdf_page_count(data)
        rate = measure_page_rate(
            engine=ENGINE_NAME,
            device=self.device,
            configured=self.settings.seconds_per_page,
        )
        estimate = page_count * rate.seconds_per_page
        if estimate > self.settings.max_seconds:
            raise AcquisitionFailed(
                f"{ACQUISITION_FAILED_PREFIX}{ACQUISITION_BUDGET_EXCEEDED}",
                f"document has {page_count} pages; at {rate.describe()} that is "
                f"{estimate:.0f}s > max_seconds {self.settings.max_seconds:g}s — "
                "refusing before conversion; no partial claims are published (D18)",
            )
        runner = self._runner(models)
        # One page image at a time: the renderer is a generator, so a long scan
        # never holds every page's ndarray at once (host-RAM bound).
        pages = _render_pdf(data, dpi=self.settings.dpi, max_side_px=self.settings.max_side_px)

        started = self._clock()
        page_rows: list[dict[str, Any]] = []
        blocks: list[dict[str, Any]] = []
        dropped_total = 0
        kept_low_devanagari_total = 0
        digits_total = 0
        conjunct_pages: list[int] = []
        scores_all: list[float] = []

        for page_no, image in enumerate(pages, start=1):
            elapsed = self._clock() - started
            if elapsed >= self.settings.max_seconds:
                raise AcquisitionFailed(
                    f"{ACQUISITION_FAILED_PREFIX}{ACQUISITION_BUDGET_EXCEEDED}",
                    f"time budget {self.settings.max_seconds:g}s exceeded at page "
                    f"{page_no}/{page_count} after {elapsed:.1f}s; no partial claims are "
                    "published (D18)",
                )
            page_blocks, page_row = self._run_page(
                page_no, image, runner, started=started, total_pages=page_count
            )
            page_rows.append(page_row)
            blocks.extend(page_blocks)
            dropped_total += page_row["dropped_low_confidence"]
            kept_low_devanagari_total += page_row["kept_low_confidence_devanagari"]
            digits_total += page_row["devanagari_digits_normalized"]
            if page_row["conjunct_risk"]:
                conjunct_pages.append(page_no)
            scores_all.extend(page_row["kept_scores"])
            # Drop this page's raster before the next render: the loop must
            # never keep two page images alive (bounded in-flight work).
            del image

        if not blocks:
            # Never let "the engine said nothing" read as a clean empty page:
            # an image-only page the engine cannot read goes to review (T3),
            # it does not become a zero-text success. The counts say *why*.
            blank_pages = sum(1 for row in page_rows if row["blank"])
            raw_boxes = sum(row["boxes_raw"] for row in page_rows)
            if blank_pages == page_count:
                why = "every page is blank (no ink at the configured DPI)"
            elif raw_boxes == 0:
                why = (
                    "the runner detected zero text boxes on non-blank pages "
                    "(render DPI/model mismatch, not a blank document)"
                )
            elif raw_boxes == dropped_total:
                why = (
                    f"all {raw_boxes} detected boxes were below "
                    f"min_box_confidence={self.settings.min_box_confidence:g} "
                    f"(devanagari {self.settings.min_box_confidence_devanagari:g})"
                )
            else:
                why = "detected boxes produced no usable transcript"
            raise TierUnavailable(
                f"{NO_TEXT_LAYER}: rapidocr found no text on {page_count} page(s) "
                f"[pages={page_count} blank={blank_pages} boxes_raw={raw_boxes} "
                f"dropped_low_confidence={dropped_total} "
                f"min_box_confidence={self.settings.min_box_confidence:g} "
                f"devanagari_min_box_confidence="
                f"{self.settings.min_box_confidence_devanagari:g} "
                f"dpi={self.settings.dpi}]; {why} — route the document to the "
                "human queue"
            )

        engine_meta = _engine_meta(
            self,
            models,
            page_rows=page_rows,
            dropped_total=dropped_total,
            kept_low_devanagari_total=kept_low_devanagari_total,
            digits_total=digits_total,
            conjunct_pages=conjunct_pages,
            scores=scores_all,
        )
        return {
            "tool": ENGINE_NAME,
            "tool_version": engine_meta["engine_version"],
            "engine": ENGINE_NAME,
            "engine_version": engine_meta["engine_version"],
            "model_ids": engine_meta["model_ids"],
            "device": self.device,
            "device_reason": self.device_reason,
            "pages": [
                {key: row[key] for key in ("page", "width", "height", "bbox", "blank")}
                for row in page_rows
            ],
            "blocks": blocks,
            "engine_meta": engine_meta,
        }

    def _run_page(
        self,
        page_no: int,
        image: Any,
        runner: Any,
        *,
        started: float,
        total_pages: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        blank = _is_blank(image)
        height, width = image.shape[0], image.shape[1]
        raw_texts: list[str] = []
        raw_scores: list[float] = []
        raw_boxes: list[tuple[float, float, float, float]] = []
        if not blank:
            try:
                output = runner(image)
            except Exception as exc:  # onnx/runtime failures are named, never silent
                raise AcquisitionFailed(
                    f"{ACQUISITION_FAILED_PREFIX}ocr_runner_failed",
                    f"rapidocr failed on page {page_no}: {type(exc).__name__}: {exc}",
                ) from exc
            texts, scores, boxes = _runner_output(output)
            raw_texts, raw_scores, raw_boxes = texts, scores, boxes

        kept: list[dict[str, Any]] = []
        dropped = 0
        kept_low_devanagari = 0
        kept_scores: list[float] = []
        digits_kept = 0
        for order, (text, score, box) in enumerate(
            zip(raw_texts, raw_scores, raw_boxes, strict=False)
        ):
            # Devanagari boxes get their own (measured) floor: the rec model is
            # systematically less confident on the script, and one global floor
            # either keeps Devanagari garbage or drops Devanagari evidence.
            devanagari_box = is_devanagari_majority(str(text))
            floor = (
                self.settings.min_box_confidence_devanagari
                if devanagari_box
                else self.settings.min_box_confidence
            )
            if score < floor:
                dropped += 1
                continue
            if score < self.settings.min_box_confidence:
                kept_low_devanagari += 1
            normalised, digits = normalise_devanagari_digits(str(text))
            digits_kept += digits
            kept.append(
                {
                    "page": page_no,
                    "block_order": order,
                    "block_bbox": [round(value, 2) for value in box],
                    "block_content": normalised,
                    "score": round(float(score), 4),
                }
            )
            kept_scores.append(float(score))
            if digits:
                logger.info("devanagari_digits page=%d normalised=%d", page_no, digits)

        page_text = "\n".join(block["block_content"] for block in kept)
        mean_score = sum(kept_scores) / len(kept_scores) if kept_scores else 0.0
        low_confidence = dropped > 0 or (
            bool(kept_scores) and mean_score < self.settings.conjunct_risk_score_max
        )
        risk = conjunct_risk(page_text, low_confidence=low_confidence)
        row = {
            "page": page_no,
            "width": int(width),
            "height": int(height),
            "bbox": [0, 0, int(width), int(height)],
            "blank": blank,
            "engine": ENGINE_NAME,
            "boxes": len(kept),
            "boxes_raw": len(raw_texts),
            "dropped_low_confidence": dropped,
            "kept_low_confidence_devanagari": kept_low_devanagari,
            "devanagari_digits_normalized": digits_kept,
            "conjunct_risk": risk,
            "mean_confidence": round(mean_score, 4) if kept_scores else None,
            "kept_scores": kept_scores,
        }
        logger.info(
            "ocr_progress page=%d/%d boxes=%d raw=%d dropped=%d conjunct_risk=%s elapsed=%.1fs",
            page_no,
            total_pages,
            row["boxes"],
            row["boxes_raw"],
            dropped,
            risk,
            self._clock() - started,
        )
        return kept, row


# --------------------------------------------------------------------------- runner glue


def _preload_cudnn() -> None:
    """Load the venv's cuDNN before RapidOCR builds its ONNX Runtime sessions.

    Phase B converts deferred documents in the parent process, and
    ``LD_LIBRARY_PATH`` only reaches the dynamic loader at process start, so the
    phased acquire child's environment fix does not apply here;
    ``cuda_env.ensure_cudnn_loaded`` registers the library's SONAME instead.
    A failure is the named ``ocr_runner_failed`` reason carrying its cause,
    never a CPU run (invariant 11).
    """
    from fmd.orchestrate import cuda_env

    try:
        cuda_env.ensure_cudnn_loaded()
    except OSError as exc:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}ocr_runner_failed",
            f"cuDNN could not be loaded for the in-process ONNX Runtime CUDA "
            f"session: {type(exc).__name__}: {exc} (no CPU fallback; invariant 11)",
        ) from exc


def build_rapidocr_runner(settings: RapidOCRSettings, device: str, models: dict[str, Path]) -> Any:
    """Construct a ``rapidocr.RapidOCR`` with explicit pinned model paths.

    All parameters come from config; the runner never downloads at serve time
    (every path is resolved by :meth:`RapidOCRBackend.resolve_models` first).
    Param names verified against ``rapidocr`` 3.10 (``Global.*`` / ``Det.*`` /
    ``Rec.*`` / ``EngineConfig.onnxruntime.*``).

    CUDA-only: the runner's own ``ProviderConfig`` always appends
    ``CPUExecutionProvider`` (and quietly runs there when CUDA is missing), so
    session construction is wrapped by :func:`_cuda_only_sessions`. Sessions are
    built eagerly here, inside that scope, so the CUDA-only provider list is
    what they get. After construction every session is verified by
    :func:`verify_cuda_sessions`: the actual provider assignment is recorded on
    the runner (``_fmd_onnx_sessions``) and any non-CUDA node is a hard failure.
    """
    device = _require_cuda_device(device)
    # Real ONNX Runtime CUDA sessions may only be built while the text model
    # server is stopped (the phase manager owns that window): the one GPU
    # cannot hold both (invariant 11).
    from fmd.orchestrate.gpu_phases import require_cuda_window

    require_cuda_window("rapidocr/T2")
    # The sessions are built in this process (Phase B runs the conversion in the
    # parent), where the acquire child's LD_LIBRARY_PATH is not in effect.
    _preload_cudnn()
    from rapidocr import RapidOCR

    params: dict[str, Any] = {
        # Keep every box: the confidence floor is applied (and counted) here,
        # not inside the runner.
        "Global.text_score": 0.0,
        "Global.log_level": "warning",
        "Det.model_path": str(models["det"]),
        "Rec.model_path": str(models["rec"]),
        "Rec.rec_keys_path": str(models["rec_keys"]),
        "Rec.lang_type": settings.lang_rec,
        "EngineConfig.onnxruntime.use_cuda": True,
    }
    if device.startswith("cuda:"):
        params["EngineConfig.onnxruntime.cuda_ep_cfg.device_id"] = int(device.split(":", 1)[1])
    with _cuda_only_sessions():
        runner = RapidOCR(params=_enum_params(params))
        runner._load_det_model()
        runner._load_rec_model()
        if getattr(runner, "use_cls", False):
            runner._load_cls_model()
    runner._fmd_onnx_sessions = verify_cuda_sessions(runner)
    return runner


def cuda_only_providers(
    *, available: list[str], cuda_ep_cfg: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    """The only execution-provider list a model session may be built with.

    ``CPUExecutionProvider`` is never returned: it is the implicit fallback
    invariant 11 forbids. When CUDA is unavailable this raises instead of
    letting ONNX Runtime quietly run the graphs on the CPU.

    ``device_id`` 0 is ONNX Runtime's CUDA default and carries no information,
    but its presence makes ONNX Runtime 1.32 probe for a *plugin* EP device
    before creating the classic CUDA provider and log a benign
    ``No registered plugin EP device found for 'CUDAExecutionProvider'``
    warning. Dropping the redundant default keeps the log honest; a non-zero
    device id is kept because it selects the GPU.
    """
    if CUDA_PROVIDER not in available:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}{CUDA_UNAVAILABLE_NO_PROVIDER}",
            f"onnxruntime reports no {CUDA_PROVIDER} (available: {list(available)}); "
            f"install the CUDA build with {INSTALL_COMMAND}",
        )
    cfg = dict(cuda_ep_cfg)
    if str(cfg.get("device_id", "")).strip() in {"", "0"}:
        cfg.pop("device_id", None)
    return [(CUDA_PROVIDER, cfg)]


def cuda_session_report(name: str, session: Any) -> dict[str, Any]:
    """Verify one ONNX Runtime session's compute is CUDA; report the assignment.

    The registered provider list alone proves nothing: ONNX Runtime always
    registers the CPU EP as the implicit default. The proof is the recorded
    node assignment (``session.record_ep_graph_assignment_info``):

    * ``CUDAExecutionProvider`` must be the first registered provider;
    * every node assigned to a provider other than CUDA must be a shape
      metadata op (``SHAPE_METADATA_OPS``, the approved invariant-11 exception);
    * any other non-CUDA assignment (Conv, MatMul, Mul, … or another EP) fails;
    * a session that recorded nothing is unverifiable, never a pass.

    The approved shape-metadata nodes are counted in the report, so a change in
    what ONNX Runtime puts on the CPU is visible in ``engine_meta``.
    """
    providers = [str(provider) for provider in session.get_providers()]
    if not providers or providers[0] != CUDA_PROVIDER:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}{CUDA_UNAVAILABLE_NO_PROVIDER}",
            f"{name} ONNX session registered {providers}, with {CUDA_PROVIDER} "
            "not first; invariant 11 forbids a CPU compute path",
        )
    raw_options = getattr(session, "get_provider_options", lambda: {})()
    provider_options = {
        str(provider): {str(key): str(value) for key, value in dict(values).items()}
        for provider, values in dict(raw_options).items()
    }
    assignment = getattr(session, "get_provider_graph_assignment_info", None)
    if assignment is None:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}{CUDA_SESSION_UNVERIFIABLE}",
            f"{name} ONNX session cannot report its EP node assignment; "
            "CUDA execution cannot be proven",
        )
    assigned: dict[str, int] = {}
    cpu_ops: dict[str, int] = {}
    cpu_node_names: list[str] = []
    foreign: dict[str, dict[str, int]] = {}
    for subgraph in assignment():
        provider = str(subgraph.ep_name)
        nodes = list(subgraph.get_nodes())
        assigned[provider] = assigned.get(provider, 0) + len(nodes)
        if provider == CUDA_PROVIDER:
            continue
        for node in nodes:
            op_type = str(node.op_type)
            if provider == CPU_PROVIDER:
                cpu_ops[op_type] = cpu_ops.get(op_type, 0) + 1
                cpu_node_names.append(f"{op_type}:{node.name}" if node.name else op_type)
            else:
                foreign.setdefault(provider, {})
                foreign[provider][op_type] = foreign[provider].get(op_type, 0) + 1
    total = sum(assigned.values())
    if total == 0:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}{CUDA_SESSION_UNVERIFIABLE}",
            f"{name} ONNX session recorded no node assignment (providers: "
            f"{providers}); CUDA execution cannot be proven",
        )
    if foreign:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}{CUDA_SESSION_CPU_NODES}",
            f"{name} ONNX session assigned nodes to non-CUDA execution "
            f"providers {foreign}; invariant 11 forbids non-CUDA compute "
            f"(providers: {providers})",
        )
    unapproved = {op: count for op, count in cpu_ops.items() if op not in SHAPE_METADATA_OPS}
    if unapproved:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}{CUDA_SESSION_CPU_NODES}",
            f"{name} ONNX session assigned {sum(unapproved.values())} of {total} "
            f"nodes to the CPU EP with unapproved op types {unapproved}; "
            f"invariant 11 forbids CPU compute (providers: {providers})",
        )
    logger.info(
        "ocr_onnx_session model=%s providers=%s nodes=%s shape_metadata=%s device_id=%s",
        name,
        providers,
        assigned,
        cpu_ops,
        provider_options.get(CUDA_PROVIDER, {}).get("device_id", "0"),
    )
    return {
        "model": name,
        "providers": providers,
        "provider_options": provider_options,
        "node_assignment": assigned,
        "nodes_total": total,
        # Approved shape-metadata exception: int64 shape tensors only.
        "shape_metadata_nodes": cpu_ops,
        "shape_metadata_node_names": cpu_node_names,
    }


def verify_cuda_sessions(runner: Any) -> list[dict[str, Any]]:
    """Verify every model session of a RapidOCR runner is CUDA-only.

    Runs after the sessions are built (and before any page is converted): a
    runner with no det/rec session, or with any node assigned outside the CUDA
    EP (other than the approved shape-metadata exception), is a named
    ``acquisition_failed`` instead of a quiet CPU run (invariant 11).
    """
    reports: list[dict[str, Any]] = []
    for name, attribute in _SESSION_COMPONENTS:
        component = getattr(runner, attribute, None)
        if component is None:
            continue
        session = getattr(getattr(component, "session", None), "session", None)
        if session is None:
            raise AcquisitionFailed(
                f"{ACQUISITION_FAILED_PREFIX}{CUDA_SESSION_UNVERIFIABLE}",
                f"rapidocr {name} component has no ONNX Runtime session to verify",
            )
        reports.append(cuda_session_report(name, session))
    missing = {"det", "rec"} - {report["model"] for report in reports}
    if missing:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}{CUDA_SESSION_UNVERIFIABLE}",
            f"rapidocr built no ONNX Runtime session for {sorted(missing)}; "
            "CUDA execution cannot be proven",
        )
    return reports


@contextlib.contextmanager
def _cuda_only_sessions() -> Iterator[None]:
    """Force RapidOCR's ONNX Runtime sessions onto a verified CUDA-only plan.

    RapidOCR exposes no provider-list or session-option knob, so for the
    duration of session construction:

    * ``ProviderConfig.get_ep_list`` returns the CUDA EP only (a missing CUDA
      EP raises; the implicit CPU EP is never in the list);
    * every ``SessionOptions`` gets
      ``session.record_ep_graph_assignment_info=1``, so
      :func:`verify_cuda_sessions` can prove which nodes are CUDA and which are
      the approved shape-metadata exception (the blanket
      ``session.disable_cpu_ep_fallback`` option is not used: ONNX Runtime
      deliberately puts shape massaging on the CPU EP, so it would reject the
      pinned model instead of proving compute placement);
    * ``InferenceSession`` is subclassed with ``enable_fallback=False``: ONNX
      Runtime's Python wrapper otherwise retries a failed CUDA session on the
      CPU providers.

    Everything is restored in ``finally``.
    """
    from rapidocr.inference_engine.onnxruntime import main as ort_main
    from rapidocr.inference_engine.onnxruntime.provider_config import ProviderConfig

    original_ep_list = ProviderConfig.get_ep_list
    original_init_sess_opts = ort_main.OrtInferSession._init_sess_opts
    original_init_sess_opts_descriptor = ort_main.OrtInferSession.__dict__["_init_sess_opts"]
    original_inference_session = ort_main.InferenceSession

    def get_ep_list(self: Any) -> list[tuple[str, dict[str, Any]]]:
        return cuda_only_providers(
            available=list(self.had_providers), cuda_ep_cfg=self.cuda_ep_cfg()
        )

    def init_sess_opts(cfg: Any) -> Any:
        options = original_init_sess_opts(cfg)
        options.add_session_config_entry(RECORD_EP_GRAPH_ASSIGNMENT, "1")
        return options

    class NoFallbackInferenceSession(original_inference_session):
        """Never retry a failed CUDA session on the CPU providers."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["enable_fallback"] = False
            super().__init__(*args, **kwargs)

    ProviderConfig.get_ep_list = get_ep_list
    ort_main.OrtInferSession._init_sess_opts = staticmethod(init_sess_opts)
    ort_main.InferenceSession = NoFallbackInferenceSession
    try:
        yield
    finally:
        ProviderConfig.get_ep_list = original_ep_list
        ort_main.OrtInferSession._init_sess_opts = original_init_sess_opts_descriptor
        ort_main.InferenceSession = original_inference_session


def _onnx_providers() -> list[str]:
    """Available onnxruntime execution providers, ``[]`` without onnxruntime.

    A presence probe, not an error path: the empty list makes the caller report
    the named ``cuda_unavailable_no_provider`` failure. The missing package is
    recorded so ``[]`` is never mistaken for "installed but no providers".
    """
    try:
        import onnxruntime
    except ImportError as exc:
        logger.debug("onnxruntime probe: not installed: %s", exc)
        return []
    return list(onnxruntime.get_available_providers())


def _runner_output(output: Any) -> tuple[list[str], list[float], list[tuple[float, ...]]]:
    """Normalise a RapidOCROutput to (texts, scores, pixel bboxes)."""
    if output is None:
        return [], [], []
    texts = list(getattr(output, "txts", None) or [])
    scores = [float(s) for s in (getattr(output, "scores", None) or [])]
    boxes = getattr(output, "boxes", None)
    flattened: list[tuple[float, ...]] = []
    if boxes is not None:
        import numpy as np

        for box in np.asarray(boxes):
            xs, ys = box[:, 0], box[:, 1]
            flattened.append((float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))
    return [str(t) for t in texts], scores, flattened


# --------------------------------------------------------------------------- rendering


def _open_pdf(data: bytes) -> Any:
    """Open PDF bytes with pypdfium2, naming the install when it is missing."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise TierUnavailable(
            "T2 rendering needs pypdfium2 (and numpy): install the extraction extra with "
            "`uv sync --all-extras`"
        ) from exc
    try:
        return pdfium.PdfDocument(data)
    except Exception as exc:
        raise TierUnavailable(f"rapidocr could not open the PDF: {exc}") from exc


def _pdf_page_count(data: bytes) -> int:
    """Page count of the PDF container, read before any rasterisation.

    The pre-conversion budget estimate needs only this number: failing after
    rendering (or after N OCR pages) loses all the work for nothing (D18).
    """
    pdf = _open_pdf(data)
    try:
        return len(pdf)
    finally:
        pdf.close()


#: Peak bytes per rendered pixel: the RGB PIL image, the BGR ndarray and the
#: contiguous copy can coexist for one page (3 bytes each). Conservative on
#: purpose: refusing one page too early is recoverable, an OOM kill is not.
RENDER_PEAK_BYTES_PER_PIXEL = 9

#: Share of the measured available host memory one page render may claim. The
#: rest is headroom for the OCR runner, the payload built from the page and any
#: concurrently in-flight document (extract concurrency).
RENDER_MEMORY_SHARE = 0.5


def _require_host_memory(
    page_no: int,
    pixels: int,
    *,
    memory_probe: Callable[[], float | None],
) -> None:
    """Refuse a page render that cannot fit in host RAM (recorded reason).

    Invariant 11 for RAM: when there is not enough memory, the answer is a
    smaller batch or an honest per-document failure - never being OOM-killed.
    An unmeasurable host is UNKNOWN: the kernel remains the only bound, said so
    in the log, and no number is invented.
    """
    projected_mib = pixels * RENDER_PEAK_BYTES_PER_PIXEL / (1024 * 1024)
    available = memory_probe()
    if available is None:
        logger.warning(
            "host memory unmeasurable (no /proc/meminfo or cgroup limit): "
            "page %d render (~%.0f MiB) cannot be preflighted",
            page_no,
            projected_mib,
        )
        return
    if projected_mib > available * RENDER_MEMORY_SHARE:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}host_memory_exhausted",
            f"page {page_no} needs ~{projected_mib:.0f} MiB to rasterise "
            f"({pixels} px x {RENDER_PEAK_BYTES_PER_PIXEL} B/px) but only "
            f"{available:.0f} MiB is available; refusing the document instead of "
            "letting the host OOM (free memory or run a smaller batch)",
        )


def _render_pdf(
    data: bytes,
    *,
    dpi: int,
    max_side_px: int,
    memory_probe: Callable[[], float | None] | None = None,
) -> Iterator[Any]:
    """Yield every page as a BGR ndarray at ``dpi`` (long side capped).

    A generator, not a list: the OCR loop consumes one page before the next is
    rendered, so a long scan holds one page image (~tens of MiB), not the whole
    document (a 500-page scan at 200 dpi used to be ~12 GiB of ndarrays - the
    host OOM killer then took the 14.3 GB python process). Before rasterising,
    the projected peak is checked against the measured available host memory:
    a page that cannot fit is refused with ``host_memory_exhausted`` instead.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise TierUnavailable(
            "T2 rendering needs pypdfium2 (and numpy): install the extraction extra with "
            "`uv sync --all-extras`"
        ) from exc
    from fmd.obs.memory import available_memory_mib

    probe = memory_probe or available_memory_mib
    pdf = _open_pdf(data)
    try:
        scale = dpi / 72.0
        for page_no, page in enumerate(pdf, start=1):
            try:
                width_pt, height_pt = page.get_size()
                width_px = max(1, int(math.ceil(width_pt * scale)))
                height_px = max(1, int(math.ceil(height_pt * scale)))
                long_side = max(width_px, height_px)
                if long_side > max_side_px:
                    factor = max_side_px / long_side
                    width_px = max(1, int(width_px * factor))
                    height_px = max(1, int(height_px * factor))
                _require_host_memory(page_no, width_px * height_px, memory_probe=probe)
                bitmap = page.render(scale=scale)
                pil = bitmap.to_pil().convert("RGB")
                array = np.asarray(pil)[:, :, ::-1]  # RGB → BGR (cv2 convention)
                long_side = max(array.shape[0], array.shape[1])
                if long_side > max_side_px:
                    factor = max_side_px / long_side
                    pil = pil.resize(
                        (max(1, int(pil.width * factor)), max(1, int(pil.height * factor)))
                    )
                    array = np.asarray(pil)[:, :, ::-1]
                contiguous = np.ascontiguousarray(array)
                # Release every intermediate before the consumer runs: the
                # only page-sized object alive is the one being OCR'd.
                del bitmap, pil, array
                yield contiguous
            finally:
                page.close()
    finally:
        pdf.close()


def _is_blank(image: Any) -> bool:
    """A page with a single uniform colour carries no ink."""
    if image is None or image.size == 0:
        return True
    return bool(image.min() == image.max())


# --------------------------------------------------------------------------- helpers


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUTHY


def _configured(value: Any, default: float) -> float:
    """A configured number, defaulting only when absent.

    ``0`` (or any explicit value) is passed through so the settings validators
    can reject it: an invalid budget is a named failure, never the default.
    """
    return default if value is None or value == "" else float(value)


def _repo_root() -> Path:
    """Nearest directory holding ``config/countries.yaml`` (fallback: cwd)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "config" / "countries.yaml").is_file():
            return parent
    return Path.cwd()


def _models_root(value: str) -> Path | None:
    """Resolve the artifacts root: env/config value, relative to the repo.

    A relative root must not depend on the process cwd: ``make extract`` runs
    ``cd packages/pipeline`` while ``uv run`` from the checkout runs at the
    root. Both must find the same ``data/rapidocr-models``.
    """
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = _repo_root() / path
    return path


def _find_model(model_id: str, root: Path | None, *, allow_bundled: bool) -> Path | None:
    """Locate a pinned model file: configured root first, runner bundle second.

    Only the detection model may fall back to the runner wheel's bundled copy;
    recognition models and dictionaries must exist at the configured root so
    the sha256-pinned artifacts (not a surprise download) are what runs.
    """
    if not model_id:
        return None
    if root is not None:
        candidate = root / model_id
        if candidate.is_file():
            return candidate
    if allow_bundled:
        try:
            import rapidocr as runner_pkg
        except ImportError as exc:
            logger.debug("model lookup: rapidocr runner not installed: %s", exc)
            return None
        bundled = Path(runner_pkg.__file__).parent / "models" / model_id
        if bundled.is_file():
            return bundled
    return None


def _execution_summary(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate verified session reports into one honest execution summary.

    ``registered_providers`` may include ``CPUExecutionProvider``: ONNX Runtime
    always registers it as the implicit default. ``node_assignment`` is the
    proof of where compute ran; with a verified runner it is CUDA only, apart
    from the approved shape-metadata exception counted in
    ``shape_metadata_nodes``. ``device_actual`` comes from the CUDA provider's
    configured device id (0 when omitted, which is ONNX Runtime's default),
    never from the request.
    """
    if not sessions:
        return {
            "verified": False,
            "registered_providers": [],
            "node_assignment": {},
            "shape_metadata_nodes": {},
            "device_actual": None,
        }
    registered = sorted({provider for report in sessions for provider in report["providers"]})
    assigned: dict[str, int] = {}
    shape_metadata: dict[str, int] = {}
    for report in sessions:
        for provider, count in report["node_assignment"].items():
            assigned[provider] = assigned.get(provider, 0) + count
        for op_type, count in report["shape_metadata_nodes"].items():
            shape_metadata[op_type] = shape_metadata.get(op_type, 0) + count
    device_ids = {
        report["provider_options"].get(CUDA_PROVIDER, {}).get("device_id", "0")
        for report in sessions
    }
    device_actual = f"cuda:{device_ids.pop()}" if len(device_ids) == 1 else "cuda"
    return {
        "verified": True,
        "registered_providers": registered,
        "node_assignment": assigned,
        "shape_metadata_nodes": shape_metadata,
        "device_actual": device_actual,
    }


def _engine_meta(
    backend: RapidOCRBackend,
    models: dict[str, Path],
    *,
    page_rows: list[dict[str, Any]],
    dropped_total: int,
    kept_low_devanagari_total: int,
    digits_total: int,
    conjunct_pages: list[int],
    scores: list[float],
) -> dict[str, Any]:
    """The reproducibility block: engine, versions, model ids, device, flags."""
    pages_public = [
        {key: value for key, value in row.items() if key != "kept_scores"} for row in page_rows
    ]
    return {
        "engine": ENGINE_NAME,
        "engine_version": _version("rapidocr"),
        "onnxruntime_version": onnxruntime_version(),
        "model_ids": {
            "det": backend.settings.det_model_id,
            "rec": backend.settings.rec_model_id,
            "rec_keys": backend.settings.rec_keys_id,
            "paths": {key: str(path) for key, path in models.items()},
        },
        "model_source": backend.settings.model_source,
        "model_sha256": backend.settings.model_sha256,
        "lang_rec": backend.settings.lang_rec,
        "granularity": "block",
        # ``device`` is the REQUESTED device; ``execution`` is what the built
        # sessions proved (actual providers and per-node assignment).
        "device": backend.device,
        "device_reason": backend.device_reason,
        "onnx_sessions": backend.onnx_sessions,
        "execution": _execution_summary(backend.onnx_sessions),
        "min_box_confidence": backend.settings.min_box_confidence,
        "min_box_confidence_devanagari": backend.settings.min_box_confidence_devanagari,
        "dropped_low_confidence_total": dropped_total,
        "kept_low_confidence_devanagari_total": kept_low_devanagari_total,
        "devanagari_digits_normalized_total": digits_total,
        "conjunct_risk_pages": conjunct_pages,
        "confidence_min": round(min(scores), 4) if scores else None,
        "confidence_mean": (round(sum(scores) / len(scores), 4) if scores else None),
        "pages": pages_public,
    }


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def onnxruntime_version() -> str | None:
    """Installed ONNX Runtime version, or ``None`` when absent (never raises).

    The installed distribution is ``onnxruntime-gpu`` (it provides the
    ``onnxruntime`` import package), so the plain ``onnxruntime`` dist name
    must not be the only one queried: doing so silently stamped
    ``onnxruntime_version=None`` on every T2 payload and left the cache
    fingerprint blind to runtime upgrades. ``onnxruntime-gpu`` wins; the
    plain name is the fallback for a CPU-only install.
    """
    for distribution in ("onnxruntime-gpu", "onnxruntime"):
        version = _version(distribution)
        if version:
            return version
    return None


__all__ = [
    "ACQUISITION_BUDGET_EXCEEDED",
    "CUDA_PROVIDER",
    "CPU_PROVIDER",
    "CUDA_PROBE_FAILED",
    "CUDA_SESSION_CPU_NODES",
    "CUDA_SESSION_UNVERIFIABLE",
    "CUDA_UNAVAILABLE_NO_PROVIDER",
    "CUDA_UNAVAILABLE_VRAM",
    "ENGINE_NAME",
    "INSTALL_COMMAND",
    "LANG_REC_DEVANAGARI",
    "LANG_REC_VALUES",
    "NO_TEXT_LAYER",
    "PREFETCH_COMMAND",
    "RECORD_EP_GRAPH_ASSIGNMENT",
    "SHAPE_METADATA_OPS",
    "RapidOCRBackend",
    "RapidOCRSettings",
    "build_rapidocr_runner",
    "conjunct_risk",
    "cuda_only_providers",
    "cuda_session_report",
    "has_devanagari",
    "is_devanagari_majority",
    "normalise_devanagari_digits",
    "onnxruntime_version",
    "verify_cuda_sessions",
    "vram_free_gib",
]


def _enum_params(params: dict) -> dict:
    """rapidocr 3.10 requires Enum values, not strings (TypeError otherwise).

    Discovered the hard way: the runner was mocked in tests, so this only surfaced
    on the first real prefetch. Maps the string config to the package's enums;
    already-Enum values are untouched. A runner without these enums, or a value
    the enum does not accept, is a version/config error and fails with the key
    and value named.
    """
    from rapidocr.utils.typings import LangRec, ModelType, OCRVersion

    mapping = {
        "Det.ocr_version": OCRVersion,
        "Rec.ocr_version": OCRVersion,
        "Det.model_type": ModelType,
        "Rec.model_type": ModelType,
        "Rec.lang_type": LangRec,
    }
    out = dict(params)
    for key, enum_cls in mapping.items():
        value = out.get(key)
        if isinstance(value, str):
            try:
                out[key] = enum_cls(value)
            except ValueError as exc:
                raise TierUnavailable(
                    f"rapidocr runner rejected {key}={value!r}: valid values are "
                    f"{[item.value for item in enum_cls]}; install the pinned runner "
                    f"version with {INSTALL_COMMAND}"
                ) from exc
    return out
