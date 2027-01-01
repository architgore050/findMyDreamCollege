"""RapidOCR (PP-OCR) T2 backend — offline tests with a mocked runner.

No network, no model downloads, no onnxruntime import: the runner, the device
probe and the clock are injected, and page rendering is patched. The real
bring-up (GPU, weights, sha256) is exercised by the documented commands in the
runbook §3, not here.
"""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pytest

from fmd.acquire.errors import AcquisitionFailed, TierUnavailable
from fmd.acquire.rapidocr_backend import (
    CUDA_UNAVAILABLE_NO_PROVIDER,
    CUDA_UNAVAILABLE_VRAM,
    ENGINE_NAME,
    LANG_REC_VALUES,
    NO_TEXT_LAYER,
    RapidOCRBackend,
    RapidOCRSettings,
    conjunct_risk,
    has_devanagari,
    is_devanagari_majority,
    normalise_devanagari_digits,
    vram_free_gib,
)
from fmd.acquire.tiers import (
    T2_BACKENDS,
    apply_anomaly_guard,
    run_tiers,
    t2_backend,
    t2_extract,
)
from fmd.acquire.types import ExtractedDoc
from tests.test_acquire_tiers import _doc, _policy, _policy_with_t2_backend

# --------------------------------------------------------------------------- fakes


class FakeOutput:
    """Shape-compatible stand-in for ``rapidocr``'s RapidOCROutput."""

    def __init__(
        self,
        txts: list[str],
        scores: list[float],
        boxes: list[list[list[float]]] | None = None,
    ) -> None:
        self.txts = tuple(txts)
        self.scores = tuple(scores)
        if boxes is None:
            boxes = [
                [
                    [0.0, float(10 + 30 * i)],
                    [100.0, float(10 + 30 * i)],
                    [100.0, float(30 + 30 * i)],
                    [0.0, float(30 + 30 * i)],
                ]
                for i in range(len(txts))
            ]
        self.boxes = np.asarray(boxes, dtype=float) if boxes else None


class FakeRunner:
    """Records the images it is called with; plays scripted outputs."""

    def __init__(self, outputs: list[FakeOutput]) -> None:
        self.outputs = list(outputs)
        self.calls: list[Any] = []

    def __call__(self, image: Any) -> FakeOutput:
        self.calls.append(image)
        if self.outputs:
            return self.outputs.pop(0)
        return FakeOutput([], [])


class FakeSession:
    """Minimal ONNX Runtime ``InferenceSession`` surface for provider checks."""

    def __init__(
        self,
        *,
        providers: tuple[str, ...] = ("CUDAExecutionProvider", "CPUExecutionProvider"),
        cuda_nodes: int = 10,
        cpu_ops: dict[str, int] | None = None,
        foreign_ops: dict[str, dict[str, int]] | None = None,
        options: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self._providers = list(providers)
        self._options = options or {provider: {} for provider in self._providers}
        self._groups: list[tuple[str, str, int]] = []
        if cuda_nodes:
            self._groups.append(("CUDAExecutionProvider", "Conv", cuda_nodes))
        for op_type, count in (cpu_ops or {}).items():
            self._groups.append(("CPUExecutionProvider", op_type, count))
        for provider, ops in (foreign_ops or {}).items():
            for op_type, count in ops.items():
                self._groups.append((provider, op_type, count))

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_provider_options(self) -> dict[str, dict[str, str]]:
        return {provider: dict(values) for provider, values in self._options.items()}

    def get_provider_graph_assignment_info(self) -> list[Any]:
        from types import SimpleNamespace

        return [
            SimpleNamespace(
                ep_name=provider,
                get_nodes=lambda op=op_type, n=count: [
                    SimpleNamespace(op_type=op, name=f"{op}_{index}") for index in range(n)
                ],
            )
            for provider, op_type, count in self._groups
        ]


class FakeComponent:
    """The RapidOCR detector/recognizer wrapper around an ORT session."""

    def __init__(self, session: FakeSession) -> None:
        self.session = type("Engine", (), {"session": session})()


def _image(*, blank: bool = False) -> Any:
    if blank:
        return np.full((80, 200, 3), 255, dtype=np.uint8)
    # Non-uniform raster: a uniform image reads as "no ink" and is skipped.
    return np.arange(80 * 200 * 3, dtype=np.uint8).reshape(80, 200, 3) % 251


PINNED_FILES = (
    "PP-OCRv6_det_small.onnx",
    "devanagari_PP-OCRv5_rec_mobile.onnx",
    "ppocrv5_devanagari_dict.txt",
)


def _settings(tmp_path, **overrides: Any) -> RapidOCRSettings:
    """Settings rooted at ``tmp_path`` with the pinned model files present."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in PINNED_FILES:
        (tmp_path / name).write_bytes(b"fake-onnx-payload")
    defaults: dict[str, Any] = {
        "device": "cuda",
        "models_root": tmp_path,
        "det_model_id": "PP-OCRv6_det_small.onnx",
        "rec_model_id": "devanagari_PP-OCRv5_rec_mobile.onnx",
        "rec_keys_id": "ppocrv5_devanagari_dict.txt",
        "model_source": "modelscope:RapidAI/RapidOCR@v3.10.0",
        "max_seconds": 600.0,
        "seconds_per_page": 2.0,
    }
    defaults.update(overrides)
    return RapidOCRSettings(**defaults)


@pytest.fixture
def models_root(tmp_path):
    """Pinned model files present under a fake artifacts root."""
    for name in PINNED_FILES:
        (tmp_path / name).write_bytes(b"fake-onnx-payload")
    return tmp_path


def _render(monkeypatch: pytest.MonkeyPatch, *images: Any) -> None:
    import fmd.acquire.rapidocr_backend as module

    # Page count is read from the PDF before rendering; keep both seams fake
    # so extract tests never need real PDF bytes.
    monkeypatch.setattr(module, "_pdf_page_count", lambda data: len(images))
    monkeypatch.setattr(module, "_render_pdf", lambda data, **kwargs: list(images))


def _recorded_conversions(root: Any, rows: list[tuple[int, int]]) -> None:
    """Write compute-metrics rows (pages, duration_ms) for the measured rate."""
    root.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "stage": "acquire",
                "phase": "convert",
                "status": "ok",
                "cache_hit": False,
                "device": "cuda",
                "ocr_engine": f"{ENGINE_NAME}/T2",
                "pages": pages,
                "duration_ms": duration_ms,
            }
        )
        for pages, duration_ms in rows
    ]
    (root / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(autouse=True)
def _cuda_only_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every backend test runs as if on a free CUDA card.

    Invariant 11 makes CUDA the only allowed device, so the provider list and
    the VRAM probe are stubbed here instead of being requested per test. The
    hard-failure tests override the stub locally.
    """
    import fmd.acquire.rapidocr_backend as module
    from fmd.orchestrate import cuda_env

    monkeypatch.setattr(module, "_onnx_providers", lambda: ["CUDAExecutionProvider"])
    monkeypatch.setattr(module, "vram_free_gib", lambda: 8.0)
    # cuDNN preloading is a process-level side effect; the runner tests that
    # assert it replace this no-op, every other test stays hermetic.
    monkeypatch.setattr(cuda_env, "ensure_cudnn_loaded", lambda: None)


@pytest.fixture(autouse=True)
def _isolated_metrics(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The budget estimate must never read the operator's real compute metrics.

    ``measure_page_rate`` reads ``data/compute-metrics`` (or FMD_METRICS_DIR);
    pointing it at the test's tmp dir keeps every test deterministic and lets
    the budget tests seed exactly the recorded conversions they mean.
    """
    from fmd.acquire.page_rate import clear_measurement_cache

    monkeypatch.setenv("FMD_METRICS_DIR", str(tmp_path / "metrics"))
    clear_measurement_cache()


# --------------------------------------------------------------------------- helpers / hygiene


def test_devanagari_script_class_and_digits() -> None:
    """Devanagari is a first-class script class: routing, digits, conjuncts."""
    assert has_devanagari("कुल शुल्क ₹५०,०००")
    assert not has_devanagari("Total fee INR 50000")
    normalised, count = normalise_devanagari_digits("कुल शुल्क ५०,००० प्रति वर्ष")
    assert normalised == "कुल शुल्क 50,000 प्रति वर्ष"
    assert count == 5  # ५० (2) + ००० (3)
    unchanged, zero = normalise_devanagari_digits("Total fee 50000")
    assert (unchanged, zero) == ("Total fee 50000", 0)


def test_devanagari_majority_selects_the_script_floor() -> None:
    """A Devanagari box is recognised by its own text; a stray glyph is not."""
    assert is_devanagari_majority("कुल शुल्क प्रति वर्ष")
    assert not is_devanagari_majority("Total fee INR 50000")
    assert not is_devanagari_majority("Total fee 50000 क")


def test_devanagari_floor_is_a_probability(tmp_path) -> None:
    with pytest.raises(TierUnavailable):
        RapidOCRSettings(
            models_root=tmp_path,
            rec_model_id="r",
            rec_keys_id="d",
            min_box_confidence_devanagari=1.5,
        )


def test_devanagari_floor_defaults_to_the_global_floor(tmp_path) -> None:
    """No measured value yet: the Devanagari floor is the global floor."""
    settings = _settings(tmp_path, min_box_confidence=0.6)
    assert settings.min_box_confidence_devanagari == 0.6


def test_devanagari_floor_comes_from_the_registry() -> None:
    """The measured floor ships in acquire.yaml: the 2026-12-13 sweep kept 0.7."""
    spec = _policy().backend("T2")
    assert (
        RapidOCRSettings.from_spec(
            spec, env={"FMD_OCR_DEVICE": "cuda"}
        ).min_box_confidence_devanagari
        == 0.7
    )
    from fmd.config.models import AcquireBackend

    # Strict ConfigModel (extra="forbid"): override the declared typed field
    # through validation, never through __pydantic_extra__ (always None).
    lowered = AcquireBackend(**{**spec.model_dump(), "min_box_confidence_devanagari": 0.5})
    assert lowered.min_box_confidence_devanagari == 0.5
    assert (
        RapidOCRSettings.from_spec(
            lowered, env={"FMD_OCR_DEVICE": "cuda"}
        ).min_box_confidence_devanagari
        == 0.5
    )


def test_swept_garbage_boxes_stay_below_the_devanagari_floor(monkeypatch, tmp_path) -> None:
    """2026-12-13 sweep (§3.8.1): the boxes a lower floor would recover are
    fragments, not text ('५२१' at 0.56, 'h३ त' at 0.60) -> 0.7 keeps them out."""
    runner = FakeRunner([FakeOutput(["५२१", "h३ त", "कुल शुल्क प्रति वर्ष"], [0.56, 0.60, 0.95])])
    backend = RapidOCRBackend(_settings(tmp_path, min_box_confidence=0.7), runner=runner)
    _render(monkeypatch, _image())
    payload = backend.extract(b"pdf")

    assert [block["block_content"] for block in payload["blocks"]] == ["कुल शुल्क प्रति वर्ष"]
    page = payload["engine_meta"]["pages"][0]
    assert page["dropped_low_confidence"] == 2
    assert page["kept_low_confidence_devanagari"] == 0


def test_conjunct_risk_requires_low_confidence() -> None:
    """Conjunct clusters at low confidence flag the page; crisp pages do not."""
    assert conjunct_risk("शक्ति और विश्व", low_confidence=True)
    assert not conjunct_risk("शक्ति और विश्व", low_confidence=False)
    assert not conjunct_risk("Total fee 50000 per year", low_confidence=True)


def test_settings_reject_unknown_lang_rec(tmp_path) -> None:
    with pytest.raises(TierUnavailable):
        RapidOCRSettings(
            models_root=tmp_path, rec_model_id="r", rec_keys_id="d", lang_rec="klingon"
        )
    assert "devanagari" in LANG_REC_VALUES and "latin" in LANG_REC_VALUES


def test_vram_probe_returns_none_without_nvidia_smi(monkeypatch, caplog) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    with caplog.at_level("DEBUG"):
        assert vram_free_gib() is None
    assert any("nvidia-smi unavailable" in record.message for record in caplog.records)


# --------------------------------------------------------------------------- device


def test_device_is_cuda_only_and_cpu_is_refused() -> None:
    """Invariant 11: CUDA is the only compute device; ``cpu`` is not a choice."""
    spec = _policy().backend("T2")
    settings = RapidOCRSettings.from_spec(spec, env={"FMD_OCR_DEVICE": "cuda"})
    assert settings.device == "cuda"
    assert settings.min_free_vram_gib >= 1.5  # onnxruntime CUDA needs ~1.5–2 GiB
    with pytest.raises(AcquisitionFailed) as excinfo:
        RapidOCRSettings.from_spec(spec, env={"FMD_OCR_DEVICE": "cpu"})
    assert "invariant 11" in str(excinfo.value)


def test_cuda_without_provider_is_a_hard_failure(monkeypatch, tmp_path) -> None:
    """Invariant 11: no silent CUDA→CPU downgrade — the stage halts visibly."""
    monkeypatch.setattr(
        "fmd.acquire.rapidocr_backend._onnx_providers", lambda: ["CPUExecutionProvider"]
    )
    backend = RapidOCRBackend(_settings(tmp_path, models_root=None, device="cuda"))
    with pytest.raises(AcquisitionFailed) as excinfo:
        backend.resolve_device()
    assert CUDA_UNAVAILABLE_NO_PROVIDER in str(excinfo.value)
    assert "no CPU fallback" in str(excinfo.value)


def test_cuda_below_vram_floor_is_a_hard_failure(monkeypatch, tmp_path) -> None:
    """cuda is opt-in and must run: a starved card fails, it does not fall back.

    Measured host fact: with llama-server resident only ~688 MiB is free, far
    under the 2.0 GiB floor — the request is refused by name, not quietly
    answered on CPU.
    """
    monkeypatch.setattr(
        "fmd.acquire.rapidocr_backend._onnx_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    backend = RapidOCRBackend(
        _settings(tmp_path, device="cuda"),
        runner=FakeRunner([FakeOutput(["Total fee INR 50000"], [0.95])]),
        vram_probe=lambda: 0.67,  # measured free VRAM with the LLM server resident
    )
    _render(monkeypatch, _image())
    with pytest.raises(AcquisitionFailed) as excinfo:
        backend.extract(b"pdf")
    assert CUDA_UNAVAILABLE_VRAM in str(excinfo.value)
    assert backend.device == "cuda"  # never downgraded
    assert backend.device_reason is None


def test_cuda_with_free_vram_is_honoured(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "fmd.acquire.rapidocr_backend._onnx_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    seen: dict[str, str] = {}

    def factory(settings, device, models):
        seen["device"] = device
        return FakeRunner([FakeOutput(["ok"], [0.99])])

    backend = RapidOCRBackend(
        _settings(tmp_path, device="cuda"), runner_factory=factory, vram_probe=lambda: 8.0
    )
    _render(monkeypatch, _image())
    payload = backend.extract(b"pdf")

    assert backend.device == "cuda"
    assert backend.device_reason is None
    assert seen["device"] == "cuda"
    assert payload["engine_meta"]["device"] == "cuda"


def test_explicit_cpu_is_refused_even_without_a_cuda_provider(monkeypatch, tmp_path) -> None:
    """An explicit CPU request is not a legitimate alternative any more."""
    monkeypatch.setattr(
        "fmd.acquire.rapidocr_backend._onnx_providers", lambda: ["CPUExecutionProvider"]
    )
    with pytest.raises(AcquisitionFailed) as excinfo:
        RapidOCRBackend(_settings(tmp_path, models_root=None, device="cpu"))
    assert "invariant 11" in str(excinfo.value)


def test_invalid_device_is_a_named_failure(tmp_path) -> None:
    with pytest.raises(TierUnavailable) as excinfo:
        RapidOCRSettings.from_spec(
            _policy_with_t2_backend("rapidocr").backend("T2"), env={"FMD_OCR_DEVICE": "tpu"}
        )
    assert "invariant 11" in str(excinfo.value)


def test_model_sessions_are_built_with_cuda_only() -> None:
    """ONNX Runtime gets exactly the CUDA EP; CPU is never in the provider list."""
    from fmd.acquire.rapidocr_backend import cuda_only_providers

    providers = cuda_only_providers(
        available=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cuda_ep_cfg={"device_id": 0, "arena_extend_strategy": "kNextPowerOfTwo"},
    )
    # device_id 0 is ONNX Runtime's default: keeping it would only trigger the
    # plugin-EP probe warning. Other options are passed through untouched.
    assert providers == [("CUDAExecutionProvider", {"arena_extend_strategy": "kNextPowerOfTwo"})]

    providers = cuda_only_providers(
        available=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cuda_ep_cfg={"device_id": 1},
    )
    assert providers == [("CUDAExecutionProvider", {"device_id": 1})]

    with pytest.raises(AcquisitionFailed) as excinfo:
        cuda_only_providers(available=["CPUExecutionProvider"], cuda_ep_cfg={})
    assert CUDA_UNAVAILABLE_NO_PROVIDER in str(excinfo.value)


def test_runner_build_refuses_a_cpu_device(tmp_path) -> None:
    from fmd.acquire.rapidocr_backend import build_rapidocr_runner

    with pytest.raises(AcquisitionFailed) as excinfo:
        build_rapidocr_runner(_settings(tmp_path), "cpu", {})
    assert "invariant 11" in str(excinfo.value)


def test_runner_build_loads_onnx_sessions_inside_the_cuda_only_scope(monkeypatch, tmp_path) -> None:
    """The provider override must wrap session construction, not follow it."""
    import contextlib
    import sys
    from types import SimpleNamespace

    import fmd.acquire.rapidocr_backend as module

    events: list[str] = []

    @contextlib.contextmanager
    def scope():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    class FakeRapidOCR:
        use_cls = False

        def __init__(self, params) -> None:
            events.append("init")

        def _load_det_model(self) -> None:
            events.append("det")
            self.text_det = FakeComponent(FakeSession())

        def _load_rec_model(self) -> None:
            events.append("rec")
            self.text_rec = FakeComponent(FakeSession())

    monkeypatch.setattr(module, "_cuda_only_sessions", scope)
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=FakeRapidOCR))

    runner = module.build_rapidocr_runner(
        _settings(tmp_path),
        "cuda",
        {"det": tmp_path / "d", "rec": tmp_path / "r", "rec_keys": tmp_path / "k"},
    )
    assert events == ["enter", "init", "det", "rec", "exit"]
    assert [report["model"] for report in runner._fmd_onnx_sessions] == ["det", "rec"]


def test_phase_b_in_process_runner_preloads_cudnn_before_sessions(monkeypatch, tmp_path) -> None:
    """Phase B converts in the parent: cuDNN is loaded before RapidOCR builds sessions."""
    import contextlib
    import sys
    from types import SimpleNamespace

    import fmd.acquire.rapidocr_backend as module
    from fmd.orchestrate import cuda_env

    events: list[str] = []

    def preload() -> None:
        events.append("cudnn")

    monkeypatch.setattr(cuda_env, "ensure_cudnn_loaded", preload)

    @contextlib.contextmanager
    def scope():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    class FakeRapidOCR:
        use_cls = False

        def __init__(self, params) -> None:
            events.append("init")

        def _load_det_model(self) -> None:
            events.append("det")
            self.text_det = FakeComponent(FakeSession())

        def _load_rec_model(self) -> None:
            events.append("rec")
            self.text_rec = FakeComponent(FakeSession())

    monkeypatch.setattr(module, "_cuda_only_sessions", scope)
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=FakeRapidOCR))

    module.build_rapidocr_runner(
        _settings(tmp_path),
        "cuda",
        {"det": tmp_path / "d", "rec": tmp_path / "r", "rec_keys": tmp_path / "k"},
    )

    assert events == ["cudnn", "enter", "init", "det", "rec", "exit"]


def test_runner_build_reports_a_cudnn_load_failure_as_ocr_runner_failed(
    monkeypatch, tmp_path
) -> None:
    """A preload failure is the named reason with its cause, never a CPU run."""
    import sys
    from types import SimpleNamespace

    import fmd.acquire.rapidocr_backend as module
    from fmd.orchestrate import cuda_env

    def fail() -> None:
        raise OSError("libcudnn.so.9: cannot open shared object file")

    monkeypatch.setattr(cuda_env, "ensure_cudnn_loaded", fail)
    built: list[str] = []

    class FakeRapidOCR:
        use_cls = False

        def __init__(self, params) -> None:
            built.append("init")

    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=FakeRapidOCR))

    with pytest.raises(AcquisitionFailed) as excinfo:
        module.build_rapidocr_runner(
            _settings(tmp_path),
            "cuda",
            {"det": tmp_path / "d", "rec": tmp_path / "r", "rec_keys": tmp_path / "k"},
        )

    assert "ocr_runner_failed" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, OSError)
    assert "libcudnn.so.9" in str(excinfo.value.__cause__)
    assert built == []


def test_session_report_proves_cuda_assignment() -> None:
    """The provider list alone is not proof; the node assignment is.

    ONNX Runtime puts shape massaging on the CPU EP by design; those nodes are
    the approved exception and are counted, while the compute stays on CUDA.
    """
    from fmd.acquire.rapidocr_backend import cuda_session_report

    report = cuda_session_report(
        "rec",
        FakeSession(
            cuda_nodes=12,
            cpu_ops={"Slice": 1, "Concat": 1},
            options={"CUDAExecutionProvider": {"do_copy_in_default_stream": "true"}},
        ),
    )
    assert report["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert report["node_assignment"] == {
        "CUDAExecutionProvider": 12,
        "CPUExecutionProvider": 2,
    }
    assert report["nodes_total"] == 14
    assert report["shape_metadata_nodes"] == {"Slice": 1, "Concat": 1}
    assert report["shape_metadata_node_names"] == ["Slice:Slice_0", "Concat:Concat_0"]
    assert report["provider_options"]["CUDAExecutionProvider"] == {
        "do_copy_in_default_stream": "true"
    }


def test_session_report_fails_on_cpu_compute() -> None:
    """A CPU-assigned compute node is an invariant-11 failure, not a statistic."""
    from fmd.acquire.rapidocr_backend import CUDA_SESSION_CPU_NODES, cuda_session_report

    with pytest.raises(AcquisitionFailed) as excinfo:
        cuda_session_report("rec", FakeSession(cuda_nodes=9, cpu_ops={"Conv": 1}))
    assert CUDA_SESSION_CPU_NODES in str(excinfo.value)
    assert "invariant 11" in str(excinfo.value)
    assert "Conv" in str(excinfo.value)


def test_session_report_fails_on_a_foreign_provider() -> None:
    from fmd.acquire.rapidocr_backend import CUDA_SESSION_CPU_NODES, cuda_session_report

    with pytest.raises(AcquisitionFailed) as excinfo:
        cuda_session_report(
            "rec",
            FakeSession(
                providers=("CUDAExecutionProvider", "TensorrtExecutionProvider"),
                cuda_nodes=9,
                foreign_ops={"TensorrtExecutionProvider": {"Conv": 1}},
            ),
        )
    assert CUDA_SESSION_CPU_NODES in str(excinfo.value)


def test_session_report_fails_without_a_recorded_assignment() -> None:
    """No recorded assignment is unverifiable, never a silent pass."""
    from fmd.acquire.rapidocr_backend import CUDA_SESSION_UNVERIFIABLE, cuda_session_report

    with pytest.raises(AcquisitionFailed) as excinfo:
        cuda_session_report("det", FakeSession(cuda_nodes=0))
    assert CUDA_SESSION_UNVERIFIABLE in str(excinfo.value)


def test_session_report_fails_without_the_cuda_provider() -> None:
    from fmd.acquire.rapidocr_backend import CUDA_UNAVAILABLE_NO_PROVIDER, cuda_session_report

    with pytest.raises(AcquisitionFailed) as excinfo:
        cuda_session_report(
            "det",
            FakeSession(
                providers=("CPUExecutionProvider",),
                cuda_nodes=0,
                cpu_ops={"Conv": 3},
            ),
        )
    assert CUDA_UNAVAILABLE_NO_PROVIDER in str(excinfo.value)


def test_runner_build_refuses_a_session_with_a_cpu_node(monkeypatch, tmp_path) -> None:
    """A CUDA-only provider list is not enough: the assignment must be CUDA too."""
    import contextlib
    import sys
    from types import SimpleNamespace

    import fmd.acquire.rapidocr_backend as module

    @contextlib.contextmanager
    def scope():
        yield

    class FakeRapidOCR:
        use_cls = False

        def __init__(self, params) -> None:
            pass

        def _load_det_model(self) -> None:
            self.text_det = FakeComponent(FakeSession(cuda_nodes=8, cpu_ops={"MatMul": 2}))

        def _load_rec_model(self) -> None:
            self.text_rec = FakeComponent(FakeSession())

    monkeypatch.setattr(module, "_cuda_only_sessions", scope)
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=FakeRapidOCR))

    with pytest.raises(AcquisitionFailed) as excinfo:
        module.build_rapidocr_runner(
            _settings(tmp_path),
            "cuda",
            {"det": tmp_path / "d", "rec": tmp_path / "r", "rec_keys": tmp_path / "k"},
        )
    assert module.CUDA_SESSION_CPU_NODES in str(excinfo.value)


def test_execution_summary_reports_actual_provider_not_requested_device() -> None:
    from fmd.acquire.rapidocr_backend import _execution_summary

    summary = _execution_summary(
        [
            {
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "provider_options": {"CUDAExecutionProvider": {"device_id": "1"}},
                "node_assignment": {"CUDAExecutionProvider": 10, "CPUExecutionProvider": 1},
                "shape_metadata_nodes": {"Slice": 1},
            },
            {
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "provider_options": {"CUDAExecutionProvider": {"device_id": "1"}},
                "node_assignment": {"CUDAExecutionProvider": 20},
                "shape_metadata_nodes": {},
            },
        ]
    )
    assert summary == {
        "verified": True,
        "registered_providers": ["CPUExecutionProvider", "CUDAExecutionProvider"],
        "node_assignment": {"CUDAExecutionProvider": 30, "CPUExecutionProvider": 1},
        "shape_metadata_nodes": {"Slice": 1},
        "device_actual": "cuda:1",
    }
    assert _execution_summary([]) == {
        "verified": False,
        "registered_providers": [],
        "node_assignment": {},
        "shape_metadata_nodes": {},
        "device_actual": None,
    }


def test_cuda_only_sessions_records_assignment_and_disables_cpu_retry(monkeypatch) -> None:
    """Assignment recording is forced and a failed CUDA session is never retried."""
    import sys
    from types import ModuleType

    import fmd.acquire.rapidocr_backend as module

    entries: dict[str, str] = {}
    captured: dict[str, Any] = {}

    class FakeSessionOptions:
        def add_session_config_entry(self, key: str, value: str) -> None:
            entries[key] = value

    class FakeInferenceSession:
        def __init__(self, *args, **kwargs) -> None:
            captured["kwargs"] = kwargs

    class FakeOrtInferSession:
        @staticmethod
        def _init_sess_opts(cfg):
            return FakeSessionOptions()

    class FakeProviderConfig:
        had_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_ep_list(self):
            return ["original"]

        def cuda_ep_cfg(self):
            return {"device_id": 0}

    provider_module = ModuleType("rapidocr.inference_engine.onnxruntime.provider_config")
    provider_module.ProviderConfig = FakeProviderConfig
    main_module = ModuleType("rapidocr.inference_engine.onnxruntime.main")
    main_module.OrtInferSession = FakeOrtInferSession
    main_module.InferenceSession = FakeInferenceSession
    package = ModuleType("rapidocr.inference_engine.onnxruntime")
    package.main = main_module
    package.provider_config = provider_module
    for name, fake in (
        ("rapidocr", ModuleType("rapidocr")),
        ("rapidocr.inference_engine", ModuleType("rapidocr.inference_engine")),
        ("rapidocr.inference_engine.onnxruntime", package),
        ("rapidocr.inference_engine.onnxruntime.main", main_module),
        ("rapidocr.inference_engine.onnxruntime.provider_config", provider_module),
    ):
        monkeypatch.setitem(sys.modules, name, fake)

    with module._cuda_only_sessions():
        FakeOrtInferSession._init_sess_opts({})
        main_module.InferenceSession("model.onnx")
        providers = FakeProviderConfig().get_ep_list()

    assert entries == {module.RECORD_EP_GRAPH_ASSIGNMENT: "1"}
    assert captured["kwargs"]["enable_fallback"] is False
    assert providers == [("CUDAExecutionProvider", {})]
    # Everything is restored afterwards.
    assert FakeProviderConfig().get_ep_list() == ["original"]
    assert isinstance(FakeOrtInferSession.__dict__["_init_sess_opts"], staticmethod)


# --------------------------------------------------------------------------- models


def test_missing_models_name_the_prefetch(tmp_path) -> None:
    """rec/dict absent under the configured root => named prefetch command."""
    root = tmp_path / "empty-root"
    _settings(root)  # writes the pinned files, then remove rec + dict
    (root / "devanagari_PP-OCRv5_rec_mobile.onnx").unlink()
    (root / "ppocrv5_devanagari_dict.txt").unlink()
    backend = RapidOCRBackend(_settings(tmp_path / "unused", models_root=root))
    with pytest.raises(TierUnavailable) as excinfo:
        backend.resolve_models()
    message = str(excinfo.value)
    assert "models_missing" in message
    assert "devanagari_PP-OCRv5_rec_mobile.onnx" in message
    assert "scripts/ocr_validate.py --prefetch" in message


def test_missing_det_names_the_install(tmp_path, monkeypatch) -> None:
    import sys

    root = tmp_path / "no-det"
    _settings(root)  # writes the pinned files, then remove the bundled det
    (root / "PP-OCRv6_det_small.onnx").unlink()
    monkeypatch.setitem(sys.modules, "rapidocr", None)  # no bundled fallback
    backend = RapidOCRBackend(_settings(tmp_path / "unused", models_root=root))
    with pytest.raises(TierUnavailable) as excinfo:
        backend.resolve_models()
    message = str(excinfo.value)
    assert "models_missing" in message
    assert "det model" in message
    assert "PP-OCRv6_det_small.onnx" in message
    assert "uv pip install" in message


def test_models_root_env_overrides_config_and_relative_config_uses_repo(
    tmp_path, monkeypatch
) -> None:
    """Env root wins; a relative config root never depends on the process cwd."""
    from types import SimpleNamespace

    from fmd.acquire.rapidocr_backend import _repo_root

    spec = SimpleNamespace(
        device="cuda",
        min_free_vram_gib=2.0,
        models={
            "det": "PP-OCRv6_det_small.onnx",
            "rec": "devanagari_PP-OCRv5_rec_mobile.onnx",
            "rec_keys": "ppocrv5_devanagari_dict.txt",
            "artifacts_root": "data/rapidocr-models",
            "sha256": {},
        },
    )
    from_config = RapidOCRSettings.from_spec(spec, env={})
    assert from_config.models_root == _repo_root() / "data" / "rapidocr-models"
    assert from_config.models_root.is_absolute()

    from_env = RapidOCRSettings.from_spec(spec, env={"FMD_RAPIDOCR_MODELS": str(tmp_path)})
    assert from_env.models_root == tmp_path


def test_missing_runner_names_the_install(tmp_path, monkeypatch) -> None:
    """Without the runner package the fix is named, not guessed at."""
    import sys

    monkeypatch.setitem(sys.modules, "rapidocr", None)  # import raises ImportError
    backend = RapidOCRBackend(_settings(tmp_path, models_root=None))
    with pytest.raises(TierUnavailable) as excinfo:
        backend._runner({})
    assert "uv pip install" in str(excinfo.value)
    assert "rapidocr>=3.10" in str(excinfo.value)


# --------------------------------------------------------------------------- extract


def test_extract_returns_blocks_engine_meta_and_pages(monkeypatch, tmp_path) -> None:
    runner = FakeRunner(
        [
            FakeOutput(
                ["Total fee", "INR ५०,००० per year"],
                [0.97, 0.93],
            )
        ]
    )
    backend = RapidOCRBackend(_settings(tmp_path), runner=runner)
    _render(monkeypatch, _image())
    payload = backend.extract(b"pdf")

    assert [block["block_content"] for block in payload["blocks"]] == [
        "Total fee",
        "INR 50,000 per year",
    ]
    assert all(block["page"] == 1 for block in payload["blocks"])
    assert payload["tool"] == ENGINE_NAME
    meta = payload["engine_meta"]
    assert meta["engine"] == "rapidocr"
    assert meta["model_ids"]["rec"] == "devanagari_PP-OCRv5_rec_mobile.onnx"
    assert meta["model_ids"]["rec_keys"] == "ppocrv5_devanagari_dict.txt"
    assert meta["granularity"] == "block"
    assert meta["lang_rec"] == "devanagari"
    page = meta["pages"][0]
    assert page["devanagari_digits_normalized"] == 5  # ५०,०००
    assert page["conjunct_risk"] is False
    assert payload["pages"][0]["width"] == 200


def test_confidence_floor_drops_and_counts(monkeypatch, tmp_path) -> None:
    """Boxes under the configured floor are dropped AND counted, never kept."""
    runner = FakeRunner([FakeOutput(["crisp text", "smudged guess"], [0.95, 0.42])])
    backend = RapidOCRBackend(_settings(tmp_path), runner=runner)
    _render(monkeypatch, _image())
    payload = backend.extract(b"pdf")

    assert [block["block_content"] for block in payload["blocks"]] == ["crisp text"]
    assert payload["engine_meta"]["pages"][0]["dropped_low_confidence"] == 1
    assert payload["engine_meta"]["dropped_low_confidence_total"] == 1


def test_devanagari_boxes_use_their_own_confidence_floor(monkeypatch, tmp_path) -> None:
    """A lowered Devanagari floor recovers Devanagari boxes, never Latin ones."""
    runner = FakeRunner(
        [FakeOutput(["शुल्क प्रति वर्ष", "smudged latin", "crisp latin"], [0.62, 0.62, 0.95])]
    )
    backend = RapidOCRBackend(
        _settings(tmp_path, min_box_confidence=0.7, min_box_confidence_devanagari=0.5),
        runner=runner,
    )
    _render(monkeypatch, _image())
    payload = backend.extract(b"pdf")

    assert [block["block_content"] for block in payload["blocks"]] == [
        "शुल्क प्रति वर्ष",
        "crisp latin",
    ]
    page = payload["engine_meta"]["pages"][0]
    assert page["dropped_low_confidence"] == 1
    assert page["kept_low_confidence_devanagari"] == 1
    assert payload["engine_meta"]["kept_low_confidence_devanagari_total"] == 1
    assert payload["engine_meta"]["min_box_confidence_devanagari"] == 0.5


def test_conjunct_risk_flagged_on_low_confidence_devanagari(monkeypatch, tmp_path) -> None:
    """शक्ति→शक्ि / विश्व→विश्ष territory: conjuncts + weak scores => flag."""
    runner = FakeRunner(
        [
            FakeOutput(
                ["संस्था की शक्ति और विश्व स्तरीय मान्यता प्रमाण पत्र"],
                [0.71],
            )
        ]
    )
    backend = RapidOCRBackend(_settings(tmp_path, conjunct_risk_score_max=0.85), runner=runner)
    _render(monkeypatch, _image())
    payload = backend.extract(b"pdf")

    assert payload["engine_meta"]["pages"][0]["conjunct_risk"] is True
    assert 1 in payload["engine_meta"]["conjunct_risk_pages"]


def test_blank_pages_produce_no_text_layer_not_a_zero(monkeypatch, tmp_path) -> None:
    """OCR empty on an image-only page => no_text_layer, review — never a 0."""
    runner = FakeRunner([])
    backend = RapidOCRBackend(_settings(tmp_path), runner=runner)
    _render(monkeypatch, _image(blank=True))
    with pytest.raises(TierUnavailable) as excinfo:
        backend.extract(b"pdf")
    message = str(excinfo.value)
    assert NO_TEXT_LAYER in message
    assert "blank=1" in message
    assert "every page is blank" in message


def test_zero_boxes_on_a_nonblank_page_names_the_reason(monkeypatch, tmp_path) -> None:
    """An empty runner result is diagnosable: raw boxes, DPI, confidence floor."""
    runner = FakeRunner([FakeOutput([], [])])
    backend = RapidOCRBackend(_settings(tmp_path), runner=runner)
    _render(monkeypatch, _image())
    with pytest.raises(TierUnavailable) as excinfo:
        backend.extract(b"pdf")
    message = str(excinfo.value)
    assert "boxes_raw=0" in message
    assert "zero text boxes" in message
    assert "dpi=" in message
    assert "blank=0" in message


def test_all_boxes_below_confidence_floor_is_named(monkeypatch, tmp_path) -> None:
    runner = FakeRunner([FakeOutput(["weak guess"], [0.1])])
    backend = RapidOCRBackend(_settings(tmp_path), runner=runner)
    _render(monkeypatch, _image())
    with pytest.raises(TierUnavailable) as excinfo:
        backend.extract(b"pdf")
    message = str(excinfo.value)
    assert "boxes_raw=1" in message
    assert "dropped_low_confidence=1" in message
    assert "min_box_confidence=0.7" in message
    assert "below" in message


def test_progress_line_per_page(monkeypatch, tmp_path, caplog) -> None:
    """A stall is visible within one page: a log line after every page."""
    import logging

    runner = FakeRunner([FakeOutput(["a"], [0.9]), FakeOutput(["b"], [0.9])])
    backend = RapidOCRBackend(_settings(tmp_path), runner=runner)
    _render(monkeypatch, _image(), _image())
    with caplog.at_level(logging.INFO, logger="fmd.acquire.rapidocr_backend"):
        backend.extract(b"pdf")
    lines = [r for r in caplog.records if "ocr_progress" in r.getMessage()]
    assert [r.getMessage().split("page=")[1].split(" ")[0] for r in lines] == ["1/2", "2/2"]


# --------------------------------------------------------------------------- budgets (D18)


def test_page_estimate_aborts_before_conversion_with_stable_reason(monkeypatch, tmp_path) -> None:
    """Too many pages for the time budget: refused before any OCR page runs."""
    runner = FakeRunner([FakeOutput(["text"], [0.9]) for _ in range(3)])
    backend = RapidOCRBackend(
        _settings(tmp_path, max_seconds=5.0, seconds_per_page=2.0), runner=runner
    )
    _render(monkeypatch, _image(), _image(), _image())
    with pytest.raises(AcquisitionFailed) as excinfo:
        backend.extract(b"pdf")
    message = str(excinfo.value)
    assert "acquisition_budget_exceeded" in message
    assert "3 pages" in message
    assert "6s" in message and "max_seconds 5s" in message
    assert runner.calls == []  # the failure is early: no page was converted


def test_page_estimate_uses_the_measured_rate(monkeypatch, tmp_path) -> None:
    """A document that fits at the measured rate is converted, not refused.

    100 pages were recorded at 0.3 s/page, so 100 pages cost ~30 s and fit a
    100 s budget; the configured 2 s/page fallback alone would have refused
    them (200 s) - the exact drained8c over-refusal.
    """
    _recorded_conversions(tmp_path / "metrics", [(100, 30000)] * 5)
    runner = FakeRunner([FakeOutput([f"page {i}"], [0.9]) for i in range(100)])
    backend = RapidOCRBackend(
        _settings(tmp_path, max_seconds=100.0, seconds_per_page=2.0), runner=runner
    )
    _render(monkeypatch, *(_image() for _ in range(100)))

    payload = backend.extract(b"pdf")

    assert len(payload["blocks"]) == 100
    assert len(runner.calls) == 100


def test_page_estimate_refusal_names_the_estimate_and_its_basis(monkeypatch, tmp_path) -> None:
    """The refusal reason carries the measured estimate and where it came from."""
    _recorded_conversions(tmp_path / "metrics", [(100, 50000)] * 4)  # 0.5 s/page
    runner = FakeRunner([])
    backend = RapidOCRBackend(
        _settings(tmp_path, max_seconds=10.0, seconds_per_page=0.1), runner=runner
    )
    _render(monkeypatch, *(_image() for _ in range(100)))

    with pytest.raises(AcquisitionFailed) as excinfo:
        backend.extract(b"pdf")

    message = str(excinfo.value)
    assert "acquisition_budget_exceeded" in message
    assert "100 pages" in message
    assert "0.50s/page" in message
    assert "p90 of 4 recorded rapidocr/cuda conversions" in message
    assert "max_seconds 10s" in message
    assert runner.calls == []


def test_page_estimate_without_history_names_the_configured_fallback(monkeypatch, tmp_path) -> None:
    """A host with no recorded conversions says so - never a silent guess."""
    runner = FakeRunner([])
    backend = RapidOCRBackend(
        _settings(tmp_path, max_seconds=5.0, seconds_per_page=2.0), runner=runner
    )
    _render(monkeypatch, _image(), _image(), _image())

    with pytest.raises(AcquisitionFailed) as excinfo:
        backend.extract(b"pdf")

    message = str(excinfo.value)
    assert "configured fallback 2s/page" in message
    assert "no recorded rapidocr/cuda conversions" in message


def test_no_page_cap_when_the_time_estimate_fits(monkeypatch, tmp_path) -> None:
    """max_seconds is the only budget: every page converts, however many there are."""
    runner = FakeRunner([FakeOutput([f"page {i}"], [0.9]) for i in range(12)])
    backend = RapidOCRBackend(
        _settings(tmp_path, max_seconds=900.0, seconds_per_page=2.0), runner=runner
    )
    _render(monkeypatch, *(_image() for _ in range(12)))
    payload = backend.extract(b"pdf")
    assert len(payload["blocks"]) == 12
    assert len(runner.calls) == 12


def test_settings_reject_a_nonpositive_budget(tmp_path) -> None:
    """A zero budget would silently disable the bound: invalid, not degraded."""
    for overrides in ({"max_seconds": 0.0}, {"seconds_per_page": 0.0}):
        with pytest.raises(TierUnavailable):
            RapidOCRSettings(models_root=tmp_path, rec_model_id="r", rec_keys_id="d", **overrides)
    # A configured 0 reaches the validator: it is never coerced to the default.
    spec = _policy().backend("T2").model_copy(update={"max_seconds": 0})
    with pytest.raises(TierUnavailable):
        RapidOCRSettings.from_spec(spec, env={"FMD_OCR_DEVICE": "cuda"})


def test_pdf_page_count_reads_the_container_before_render() -> None:
    """The pre-conversion estimate uses the real PDF page count, not a guess."""
    import fmd.acquire.rapidocr_backend as module

    pdfium = pytest.importorskip("pypdfium2")
    pdf = pdfium.PdfDocument.new()
    try:
        pdf.new_page(72, 72)
        pdf.new_page(72, 72)
        buffer = io.BytesIO()
        pdf.save(buffer)
    finally:
        pdf.close()
    assert module._pdf_page_count(buffer.getvalue()) == 2


def test_time_budget_aborts_with_stable_reason(monkeypatch, tmp_path) -> None:
    """A slow page hits the single wall-clock budget: named abort, no partial claims."""
    ticks = iter([0.0, 0.0, 1000.0, 1000.0, 1000.0])
    runner = FakeRunner([FakeOutput(["text"], [0.9]) for _ in range(3)])
    backend = RapidOCRBackend(
        _settings(tmp_path, max_seconds=900.0), runner=runner, clock=lambda: next(ticks)
    )
    _render(monkeypatch, _image(), _image())
    with pytest.raises(AcquisitionFailed) as excinfo:
        backend.extract(b"pdf")
    assert "acquisition_budget_exceeded" in str(excinfo.value)
    assert "no partial claims" in str(excinfo.value)


def test_run_tiers_never_falls_back_after_a_budget_abort(tmp_path) -> None:
    """An aborted OCR publishes no claims and no T0 fallback (D18)."""
    from fmd.acquire.errors import ACQUISITION_FAILED_PREFIX

    def aborted(_: bytes) -> ExtractedDoc:
        raise AcquisitionFailed(
            f"{ACQUISITION_FAILED_PREFIX}acquisition_budget_exceeded",
            "time budget exceeded at page 7/200",
        )

    with pytest.raises(AcquisitionFailed):
        run_tiers(b"pdf", policy=_policy(), t0=lambda _: _doc(""), t2=aborted)


# --------------------------------------------------------------------------- tier wiring


def test_registry_default_backend_is_rapidocr_and_matrix_is_closed() -> None:
    assert T2_BACKENDS == ("rapidocr", "qwen3vl", "paddleocr")
    assert t2_backend(_policy()) == "rapidocr"


def test_unknown_t2_backend_is_a_named_failure() -> None:
    policy = _policy_with_t2_backend("bogus")
    with pytest.raises(AcquisitionFailed) as excinfo:
        t2_backend(policy)
    assert "unknown_t2_backend" in str(excinfo.value)


def test_config_loader_rejects_unknown_backend(tmp_path) -> None:
    """The registry validation rejects a backend outside the matrix."""
    import shutil

    from fmd.config import ConfigError
    from fmd.config.loader import load_registry

    config_dir = tmp_path / "config"
    source = __import__("pathlib").Path(__file__).resolve().parents[3] / "config"
    shutil.copytree(source, config_dir)
    acquire = (config_dir / "acquire.yaml").read_text(encoding="utf-8")
    acquire = acquire.replace("backend: ${FMD_T2_BACKEND:-rapidocr}", "backend: turboocr")
    (config_dir / "acquire.yaml").write_text(acquire, encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir=config_dir)
    assert any("backends.T2.backend" in error for error in excinfo.value.errors)


def test_t2_extract_through_rapidocr_carries_engine_metadata(monkeypatch, tmp_path) -> None:
    """t2_extract (registry default) → payload → ExtractedDoc.engine_meta."""
    import fmd.acquire.rapidocr_backend as backend_module
    from fmd.config.loader import reset_registry_cache

    monkeypatch.setenv("FMD_RAPIDOCR_MODELS", str(tmp_path))
    monkeypatch.setenv("FMD_OCR_DEVICE", "cuda")
    reset_registry_cache()
    try:
        for name in (
            "PP-OCRv6_det_small.onnx",
            "devanagari_PP-OCRv5_rec_mobile.onnx",
            "ppocrv5_devanagari_dict.txt",
        ):
            (tmp_path / name).write_bytes(b"fake")
        runner = FakeRunner([FakeOutput(["Total fee INR 50000"], [0.95])])
        monkeypatch.setattr(backend_module, "_pdf_page_count", lambda data: 1)
        monkeypatch.setattr(backend_module, "_render_pdf", lambda data, **kw: [_image()])
        monkeypatch.setattr(
            backend_module,
            "build_rapidocr_runner",
            lambda settings, device, models: runner,
        )

        doc = t2_extract(b"pdf")
        assert doc.tier == "T2"
        assert doc.tool == "rapidocr"
        assert doc.engine_meta is not None
        assert doc.engine_meta["engine"] == "rapidocr"
        assert doc.engine_meta["model_ids"]["det"] == "PP-OCRv6_det_small.onnx"
        assert doc.bbox_granularity == "block"
        structure = doc.to_structure()
        assert structure["engine_meta"]["engine"] == "rapidocr"
    finally:
        monkeypatch.delenv("FMD_RAPIDOCR_MODELS", raising=False)
        reset_registry_cache()


def test_http_payloads_get_synthesised_engine_meta() -> None:
    """Qwen3-VL/paddle HTTP payloads record engine + model even without a block."""
    from fmd.acquire.tiers import _engine_meta_of

    spec = _policy().backend("T2")
    meta = _engine_meta_of(
        {"engine": "qwen3vl", "tool_version": "0.33.0", "model": "Qwen3-VL-8B-Instruct"},
        spec,
    )
    assert meta["engine"] == "qwen3vl"
    assert meta["model_ids"] == {"model": "Qwen3-VL-8B-Instruct"}
    assert meta["granularity"] == "block"
    assert _engine_meta_of({"text": "x"}, spec) is None


def test_engine_provenance_lands_on_the_claim_qualifier() -> None:
    """engine + engine_version + model_ids persisted on the claim qualifier."""
    from pydantic import BaseModel

    from fmd.extract.pipeline import _attach_engine_provenance

    doc = _doc("Total fee INR 50000", tier="T2")
    doc = doc.__class__(
        **{
            **doc.__dict__,
            "engine_meta": {
                "engine": "rapidocr",
                "engine_version": "3.10.0",
                "model_ids": {
                    "det": "PP-OCRv6_det_small.onnx",
                    "rec": "devanagari_PP-OCRv5_rec_mobile.onnx",
                },
                "device": "cuda",
                "device_reason": None,
                "execution": {
                    "verified": True,
                    "registered_providers": ["CPUExecutionProvider", "CUDAExecutionProvider"],
                    "node_assignment": {"CUDAExecutionProvider": 1042},
                    "device_actual": "cuda:0",
                },
                "granularity": "block",
                "pages": [
                    {
                        "page": 1,
                        "conjunct_risk": True,
                        "dropped_low_confidence": 3,
                        "devanagari_digits_normalized": 4,
                    }
                ],
            },
        }
    )

    class Claim(BaseModel):
        qualifier: dict = {}

    claim = _attach_engine_provenance(Claim(qualifier={"page_no": 1}), doc)
    assert claim.qualifier["ocr_engine"] == "rapidocr"
    assert claim.qualifier["ocr_engine_version"] == "3.10.0"
    assert claim.qualifier["ocr_model_ids"]["rec"] == "devanagari_PP-OCRv5_rec_mobile.onnx"
    assert claim.qualifier["ocr_device"] == "cuda"
    assert claim.qualifier["ocr_device_actual"] == "cuda:0"
    assert claim.qualifier["ocr_node_assignment"] == {"CUDAExecutionProvider": 1042}
    assert claim.qualifier["conjunct_risk"] is True
    assert claim.qualifier["ocr_dropped_low_confidence"] == 3
    assert claim.qualifier["devanagari_digits_normalized"] == 4

    born_digital = _attach_engine_provenance(Claim(qualifier={}), _doc("x", tier="T0"))
    assert born_digital.qualifier == {}


def test_repetition_loop_in_rapidocr_payload_routes_to_t3() -> None:
    payload = {
        "tool": "rapidocr",
        "engine": "rapidocr",
        "pages": [{"page": 1, "width": 600, "height": 800, "bbox": [0, 0, 600, 800]}],
        "blocks": [
            {
                "page": 1,
                "block_order": 0,
                "block_bbox": [0, 0, 100, 20],
                "block_content": "Fee 50000 " * 71,
                "score": 0.95,
            }
        ],
        "engine_meta": {"engine": "rapidocr", "granularity": "block", "pages": []},
    }

    class Backend:
        def extract(self, data: bytes) -> dict:
            return payload

    doc = t2_extract(b"pdf", backend=Backend())
    assert doc.engine_meta is not None
    guarded = apply_anomaly_guard(doc, _policy())
    assert guarded.tier == "T3"
    assert guarded.needs_review is True
    assert guarded.guard_trips_by_name() == {"repetition_loop": 1}


# --------------------------------------------------------------------------- Devanagari capability


def test_devanagari_rec_model_id_is_in_the_runner_manifest() -> None:
    """The pinned Devanagari rec model id exists in the runner's model manifest.

    Skipped where the runner wheel is not installed (CI runs offline); the
    real check is `uv run pytest tests/test_acquire_rapidocr.py -q` on the GPU
    host after `uv pip install "rapidocr>=3.10" "onnxruntime-gpu>=1.32"`.
    """
    try:
        import rapidocr
    except ImportError:
        pytest.skip("rapidocr runner not installed in this environment (offline CI)")
    manifest = (
        __import__("pathlib").Path(rapidocr.__file__).resolve().parent / "default_models.yaml"
    )
    assert manifest.is_file()
    text = manifest.read_text(encoding="utf-8")
    assert "devanagari_PP-OCRv5_rec_mobile" in text
    assert "d6f0a906580e3fa6b324a318718f1f31f268b6ea8ef985f91c2012a37f52c91e" in text


def test_devanagari_input_routes_to_the_pinned_rec_model(tmp_path, monkeypatch) -> None:
    """A Devanagari page is recognised by the pinned Devanagari rec model."""
    captured: dict[str, Any] = {}

    def factory(settings, device, models):
        captured["lang_type"] = settings.lang_rec
        captured["rec_model_path"] = models["rec"]
        captured["rec_keys_path"] = models["rec_keys"]
        return FakeRunner([FakeOutput(["कुल शुल्क ५०,०००"], [0.94])])

    backend = RapidOCRBackend(_settings(tmp_path), runner_factory=factory, vram_probe=lambda: 8.0)
    _render(monkeypatch, _image())
    payload = backend.extract(b"pdf")

    assert captured["lang_type"] == "devanagari"
    assert captured["rec_model_path"].name == "devanagari_PP-OCRv5_rec_mobile.onnx"
    assert captured["rec_keys_path"].name == "ppocrv5_devanagari_dict.txt"
    assert has_devanagari(payload["blocks"][0]["block_content"])


def test_devanagari_page_through_the_pipeline_stays_guarded(tmp_path, monkeypatch) -> None:
    """End-to-end: Devanagari scan → rapidocr → canonical text keeps the script."""
    runner = FakeRunner([FakeOutput(["कुल शुल्क ५०,००० प्रति वर्ष"], [0.94])])
    backend = RapidOCRBackend(_settings(tmp_path), runner=runner)
    _render(monkeypatch, _image())
    payload = backend.extract(b"pdf")
    assert any("शुल्क" in block["block_content"] for block in payload["blocks"])


# ------------------------------------------------- host-RAM bounding (streaming)


def _pdf_with_pages(count: int) -> bytes:
    """A real ``count``-page PDF (pypdfium2-built) for the renderer tests."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument.new()
    for _ in range(count):
        pdf.new_page(120, 80)
    buffer = io.BytesIO()
    pdf.save(buffer)
    return buffer.getvalue()


def test_render_pdf_is_a_lazy_one_page_at_a_time_generator() -> None:
    """The renderer streams: nothing is rendered or probed before it is needed.

    The old implementation returned every page's ndarray at once - a 500-page
    scan is ~12 GiB - which is how the host OOM killer found a 14.3 GB python
    process. A generator keeps exactly one page image alive.
    """
    import inspect

    import fmd.acquire.rapidocr_backend as module

    data = _pdf_with_pages(2)
    probes: list[int] = []

    def probe() -> float:
        probes.append(1)
        return 4096.0

    pages = module._render_pdf(data, dpi=72, max_side_px=1000, memory_probe=probe)
    assert inspect.isgenerator(pages)
    assert probes == []  # no page rendered (or measured) up front
    first = next(pages)
    assert first.shape[:2] == (80, 120)
    assert len(probes) == 1  # measured per page, not per document
    pages.close()


def test_render_pdf_refuses_a_page_that_cannot_fit() -> None:
    """No host RAM for the raster ⇒ a recorded reason, never an OOM kill."""
    import fmd.acquire.rapidocr_backend as module

    pages = module._render_pdf(
        _pdf_with_pages(1), dpi=72, max_side_px=1000, memory_probe=lambda: 0.01
    )
    with pytest.raises(AcquisitionFailed, match="host_memory_exhausted") as raised:
        next(pages)
    assert "available" in str(raised.value)
    pages.close()


def test_render_pdf_unmeasurable_host_is_unknown_not_zero(caplog) -> None:
    """An unmeasurable host is UNKNOWN: render (kernel is the only bound), say so."""
    import fmd.acquire.rapidocr_backend as module

    with caplog.at_level("WARNING"):
        page = next(
            module._render_pdf(
                _pdf_with_pages(1), dpi=72, max_side_px=1000, memory_probe=lambda: None
            )
        )
    assert page.shape[:2] == (80, 120)
    assert any("unmeasurable" in record.message for record in caplog.records)


def test_extract_consumes_one_page_before_rendering_the_next(monkeypatch, tmp_path) -> None:
    """Bounded in-flight pages: page N+1 is rasterised only after N was OCR'd."""
    import fmd.acquire.rapidocr_backend as module

    rendered: list[int] = []

    def fake_render(data: bytes, **kwargs: Any):
        for index in range(1, 4):
            rendered.append(index)
            yield _image()

    class ObservingRunner(FakeRunner):
        def __init__(self) -> None:
            super().__init__([FakeOutput([f"page {index}"], [0.9]) for index in range(1, 4)])
            self.rendered_at_call: list[int] = []

        def __call__(self, image: Any) -> Any:
            self.rendered_at_call.append(len(rendered))
            return super().__call__(image)

    runner = ObservingRunner()
    backend = RapidOCRBackend(_settings(tmp_path), runner=runner)
    monkeypatch.setattr(module, "_pdf_page_count", lambda data: 3)
    monkeypatch.setattr(module, "_render_pdf", fake_render)

    payload = backend.extract(b"pdf")

    # The runner for page k saw exactly k rendered pages, never all of them.
    assert runner.rendered_at_call == [1, 2, 3]
    assert len(payload["pages"]) == 3
