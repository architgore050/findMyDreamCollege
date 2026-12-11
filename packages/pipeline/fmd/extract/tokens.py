"""Token counting for context-window sizing (CPU-only, offline).

Why this exists
---------------
Windows used to be sized in characters with an assumed 4.0 chars/token. The
served GGUF tokenizer measures a median of 3.175 chars/token (p10 2.0) on the
held corpus, so windows were ~25% larger than the budget claimed: recorded runs
overflowed the served 65,536-token context on the *first* window of 6 of 8
chunked documents while the chunking record still claimed full page coverage.
Sizing must happen in tokens, against the served model's own tokenizer when it
can be loaded, and otherwise against a deliberately conservative ratio.

Two counters, one interface (``count(text) -> int`` + ``source``):

* :class:`MeasuredTokenCounter` — the served model's GGUF vocabulary, loaded
  through the installed llama.cpp shared library with ``vocab_only=True`` and
  ``n_gpu_layers=0``: CPU only, no weights, no CUDA allocation. Loaded once per
  process and cached by ``(model_path, lib_path)``.
* :class:`EstimatedTokenCounter` — ``ceil(chars / chars_per_token)`` with the
  conservative default ratio (2.0: the measured p10).

Resolution policy (``config/models.yaml:chunking.tokenizer``):

* ``auto``      — measured when configured and loadable, else estimated; the
  reason is carried in ``detail`` and recorded in the chunk summary, so a
  fallback is visible, never silent.
* ``measured``  — measured or :class:`TokenizerUnavailable` (invariant 11: the
  operator asked for exact sizing, a fallback would hide a misconfiguration).
* ``estimated`` — always the conservative estimate.

The llama.cpp C ABI is version-coupled: the ``llama_model_params`` layout below
matches the library this repo was built against. The measured path is opt-in
(``FMD_TOKENIZER_MODEL`` + ``FMD_LLAMA_CPP_LIB``), so an ABI mismatch in another
deployment degrades to the estimate (``auto``) or fails loudly (``measured``)
instead of changing an extraction result.
"""

from __future__ import annotations

import ctypes as C
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

#: Fallback ratio when the served tokenizer is not available. Conservative on
#: purpose: the served tokenizer measures median 3.175 chars/token and p10 2.0
#: across the held corpus, so 2.0 never over-fills a window for 90% of it and
#: the hard token guard (``fmd.extract.chunking._bounded_end``) covers the rest
#: whenever a real counter is in use.
DEFAULT_CHARS_PER_TOKEN = 2.0

TOKENIZER_POLICIES = ("auto", "measured", "estimated")


class TokenizerUnavailable(RuntimeError):
    """``tokenizer: measured`` was requested but no measured counter can load."""


class TokenCounter(Protocol):
    """What window sizing needs from a tokenizer: a count and its provenance."""

    source: str
    detail: str | None

    def count(self, text: str) -> int: ...


@dataclass(frozen=True)
class EstimatedTokenCounter:
    """Conservative character-based estimate (the offline default)."""

    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
    detail: str | None = None
    source: str = field(default="estimated", init=False)

    def count(self, text: str) -> int:
        body = len(text or "")
        if self.chars_per_token <= 0:
            return body
        return math.ceil(body / self.chars_per_token)


@dataclass(frozen=True)
class MeasuredTokenCounter:
    """The served model's own tokenizer (GGUF vocab through llama.cpp)."""

    tokenizer: _LlamaCppTokenizer
    detail: str | None = None
    source: str = field(default="measured", init=False)

    def count(self, text: str) -> int:
        return self.tokenizer.count(text)


#: ``ggml_log_callback``: level, message, user data.
_LOG_CALLBACK = C.CFUNCTYPE(None, C.c_int, C.c_char_p, C.c_void_p)


class _ModelParams(C.Structure):
    """``llama_model_params`` for the installed llama.cpp (version-coupled)."""

    _fields_ = [
        ("devices", C.c_void_p),
        ("tensor_buft_overrides", C.c_void_p),
        ("n_gpu_layers", C.c_int32),
        ("split_mode", C.c_int),
        ("load_mode", C.c_int),
        ("lazy_mode", C.c_int),
        ("main_gpu", C.c_int32),
        ("tensor_split", C.POINTER(C.c_float)),
        ("progress_callback", C.c_void_p),
        ("progress_callback_user_data", C.c_void_p),
        ("kv_overrides", C.c_void_p),
        ("vocab_only", C.c_bool),
        ("check_tensors", C.c_bool),
        ("use_extra_bufts", C.c_bool),
        ("no_host", C.c_bool),
        ("no_alloc", C.c_bool),
        ("load_mtp", C.c_bool),
    ]


class _LlamaCppTokenizer:
    """GGUF vocabulary loaded from llama.cpp; tokenizes on the CPU.

    Only the vocabulary is loaded (``vocab_only``), so this costs a fraction of
    the model's memory. The model is pinned to the CPU device list (and zero GPU
    layers): without the device pin llama.cpp picks the CUDA device even for a
    vocab-only load, which is unacceptable next to a served model on a 16 GB
    card. The handle lives for the process lifetime; the OS reclaims it at exit
    and a reload would re-read the same vocab for no benefit.
    """

    def __init__(self, model_path: str, lib_path: str) -> None:
        lib = C.CDLL(lib_path)
        lib.llama_model_default_params.restype = _ModelParams
        lib.llama_model_load_from_file.restype = C.c_void_p
        lib.llama_model_load_from_file.argtypes = [C.c_char_p, _ModelParams]
        lib.llama_model_get_vocab.restype = C.c_void_p
        lib.llama_model_get_vocab.argtypes = [C.c_void_p]
        lib.llama_tokenize.restype = C.c_int
        lib.llama_tokenize.argtypes = [
            C.c_void_p,
            C.c_char_p,
            C.c_int32,
            C.POINTER(C.c_int32),
            C.c_int32,
            C.c_bool,
            C.c_bool,
        ]
        # Keep llama.cpp's loader chatter (a full GGUF metadata dump) out of the
        # pipeline log; the sizing decision is recorded by this module instead.
        self._quiet = _LOG_CALLBACK(lambda level, message, user_data: None)
        lib.llama_log_set.argtypes = [_LOG_CALLBACK, C.c_void_p]
        lib.llama_log_set.restype = None
        lib.llama_log_set(self._quiet, None)
        self._lib = lib
        self._cpu_devices = self._cpu_device_list(lib_path)
        params = lib.llama_model_default_params()
        params.vocab_only = True
        params.n_gpu_layers = 0
        if self._cpu_devices is not None:
            params.devices = C.cast(self._cpu_devices, C.c_void_p)
        self._model = lib.llama_model_load_from_file(model_path.encode(), params)
        if not self._model:
            raise OSError(f"could not load the GGUF vocabulary from {model_path}")
        self._vocab = lib.llama_model_get_vocab(self._model)

    @staticmethod
    def _cpu_device_list(lib_path: str) -> Any:
        """A ``[CPU device, NULL]`` list for ``llama_model_params.devices``.

        Returns ``None`` when libggml or its device API is not resolvable (the
        load still works, it just may not be pinned to the CPU).
        """
        candidate = Path(lib_path).parent / "libggml.so"
        if not candidate.is_file():
            return None
        try:
            ggml = C.CDLL(str(candidate))
            ggml.ggml_backend_dev_by_type.restype = C.c_void_p
            ggml.ggml_backend_dev_by_type.argtypes = [C.c_int]
            cpu = ggml.ggml_backend_dev_by_type(0)  # GGML_BACKEND_DEVICE_TYPE_CPU
        except (OSError, AttributeError):
            return None
        if not cpu:
            return None
        return (C.c_void_p * 2)(cpu, None)

    def count(self, text: str) -> int:
        if not text:
            return 0
        data = text.encode("utf-8", errors="replace")
        capacity = len(data) + 16
        buffer = (C.c_int32 * capacity)()
        count = self._lib.llama_tokenize(
            self._vocab, data, len(data), buffer, capacity, False, False
        )
        if count < 0:
            raise RuntimeError(f"llama_tokenize failed ({count}) for {len(data)} bytes")
        return int(count)


#: Loaded vocabularies, keyed by (model_path, lib_path). A failed load is not
#: cached, so a fixed path can succeed on the next call.
_TOKENIZERS: dict[tuple[str, str], _LlamaCppTokenizer] = {}


def _load_tokenizer(model_path: str, lib_path: str) -> _LlamaCppTokenizer:
    key = (model_path, lib_path)
    if key not in _TOKENIZERS:
        _TOKENIZERS[key] = _LlamaCppTokenizer(model_path, lib_path)
    return _TOKENIZERS[key]


def resolve_token_counter(
    policy: str = "auto",
    *,
    model_path: str | None = None,
    lib_path: str | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> TokenCounter:
    """Pick the measured counter when possible, else the conservative estimate.

    ``policy`` is ``auto`` (fallback allowed, reason recorded), ``measured``
    (raise :class:`TokenizerUnavailable` when it cannot load) or ``estimated``.
    """
    name = str(policy or "auto").strip().lower()
    if name not in TOKENIZER_POLICIES:
        raise ValueError(
            f"unknown tokenizer policy {policy!r}; expected one of {', '.join(TOKENIZER_POLICIES)}"
        )
    ratio = float(chars_per_token)
    if name == "estimated":
        return EstimatedTokenCounter(
            chars_per_token=ratio, detail="policy: estimated (conservative chars/token)"
        )
    missing = [
        variable
        for variable, value in (
            ("FMD_TOKENIZER_MODEL", model_path),
            ("FMD_LLAMA_CPP_LIB", lib_path),
        )
        if not value
    ]
    if missing:
        detail = f"measured tokenizer not configured ({', '.join(missing)} unset)"
        if name == "measured":
            raise TokenizerUnavailable(
                f"{detail}; set both or use tokenizer: estimated in config/models.yaml"
            )
        return EstimatedTokenCounter(
            chars_per_token=ratio,
            detail=f"{detail}; using {ratio:g} chars/token",
        )
    try:
        tokenizer = _load_tokenizer(str(model_path), str(lib_path))
    except Exception as exc:  # noqa: BLE001 - any load fault falls back visibly
        detail = f"measured tokenizer failed to load ({type(exc).__name__}: {exc})"
        if name == "measured":
            raise TokenizerUnavailable(detail) from exc
        return EstimatedTokenCounter(
            chars_per_token=ratio,
            detail=f"{detail}; using {ratio:g} chars/token",
        )
    return MeasuredTokenCounter(tokenizer, detail=f"GGUF vocabulary via llama.cpp ({model_path})")


__all__ = [
    "DEFAULT_CHARS_PER_TOKEN",
    "TOKENIZER_POLICIES",
    "EstimatedTokenCounter",
    "MeasuredTokenCounter",
    "TokenCounter",
    "TokenizerUnavailable",
    "resolve_token_counter",
]
