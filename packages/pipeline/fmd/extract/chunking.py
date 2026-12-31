"""Token-budgeted context windows for long documents (W4, brief §9).

Why this exists
---------------
The served context is finite (``config/models.yaml:profiles.bulk_extract.
context_tokens`` — 65536 on the host server). An annual report is 150–300
pages, far past it; before this module the whole canonical text went into one
``user_message`` and the provider answered HTTP 400 with ``request (195492
tokens) exceeds the available context size (65536)``, which was classified
``http_error`` — a network shape — so a sizing fault looked like an outage.
This module sizes windows from the profile's real budget, plans deterministic
overlapping windows over the canonical text, classifies provider failures
honestly, dedupes the claims overlapping windows agree on, and caps how many
windows one document may cost per run.

Contract with the pipeline
--------------------------
* A window is a **verbatim slice** of the canonical text built by
  ``fmd/acquire/canonical.py`` — never a rewrite. The model quotes from the
  window; validation resolves the quote against the window text exactly as it
  would in the single-pass path; the resolved offsets are shifted by the
  window's absolute start (:func:`to_absolute_offsets`) so every stored
  ``char_start``/``char_end`` is **global** in the original canonical text and
  every downstream consumer (bbox projection, page mapping, verifier windows)
  works unchanged.
* Cuts snap back to page boundaries (blank-line separated blocks), then line
  boundaries, and every window after the first starts ``overlap_chars`` before
  the previous cut, so a quote that straddles a cut is whole in at least one of
  the two neighbouring windows.
* The same fact recovered from two overlapping windows must become one claim:
  :func:`dedupe_claims` merges by ``(predicate, span)`` or by
  ``(predicate, normalised value, row context)``.
* Window planning is pure and deterministic — no clock, no network, no model —
  because resume depends on reproducing the same windows across runs.

Structural windowing (``extract.window.strategy: structural``)
--------------------------------------------------------------
The ``fixed`` strategy steps a character budget with overlap, so a
long document re-reads the same text at every cut and can cut a table between
its header and its rows. ``structural`` instead packs whole structural units
(sections from the outline, table blocks with their header and caption) into
one window, cuts at section starts, and overlaps only when a single section is
larger than the budget (the overlap stays inside that section). Every window
is still a verbatim slice of the canonical text, so span resolution is
unchanged. ``extract.window.max_window_chars`` is the hard guard: no window
body exceeds it, and a protected table larger than the guard is split only at
line boundaries with the split counted in the plan (never silent).
``structural`` is the configured default (document-reading-strategy.md DR-1);
``fixed`` stays selectable for replaying the W4 behaviour.

Claim dedupe (``extract.dedupe.similarity``)
-------------------------------------------
Exact keys (span, then predicate+value+location) always merge. When the
configured similarity is below 1.0, two claims with the same predicate and the
same location (table row, row label, context quote or section identity) also
merge when their normalised values are at least that similar. This only
removes duplicate claims: span resolution and publication matching stay
verbatim and are untouched by this setting.

Token-accurate sizing
---------------------
Windows are budgeted in **tokens**, not chars. The served GGUF tokenizer
measures a median 3.175 chars/token (p10 2.0) on the held corpus, so the old
4.0-chars/token assumption over-filled windows and the first window of most
chunked documents died with ``context_exceeded`` while the plan still claimed
full coverage. :func:`plan_windows` now accepts an optional token counter
(:mod:`fmd.extract.tokens`) and a hard ``token_budget``: every emitted window is
measured, and a window that would exceed the budget is shrunk to the largest
fitting prefix (boundary-aligned) before it is planned. ``token_source`` on the
plan records ``measured`` (the served tokenizer) or ``estimated`` (the
conservative fallback ratio), so a sizing decision is never anonymous. The
token guard applies to both window strategies.

Failure codes owned here: ``context_exceeded`` (a sizing fault, before or at
call time), ``chunk_failed:<n>`` (window ``n`` failed; ``n`` is the 1-based
window ordinal) and ``chunk_budget_exhausted`` (the per-document window cap
stopped the plan with pages still uncovered).
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any

from fmd.extract.tokens import (
    DEFAULT_CHARS_PER_TOKEN,
    TOKENIZER_POLICIES,
    TokenCounter,
    resolve_token_counter,
)
from fmd.extract.validate import canonicalise

CONTEXT_EXCEEDED = "context_exceeded"
CHUNK_FAILED_PREFIX = "chunk_failed:"
CHUNK_BUDGET_EXHAUSTED = "chunk_budget_exhausted"

#: Lowercase signatures a provider prints when the request cannot fit the
#: served context. The first is the measured llama.cpp answer (runbook §2.7)
#: that used to be recorded as ``http_error``; the rest cover vLLM, OpenAI,
#: Anthropic and Gemini phrasings. Matched against exception text only — never
#: against a status code, which every provider shapes differently.
OVERFLOW_SIGNATURES = (
    "exceeds the available context size",
    "exceeds the context length",
    "exceeds the maximum number of tokens",
    "maximum context length",
    "context length exceeded",
    "context_length_exceeded",
    "input length exceeds",
    "too many input tokens",
    "prompt is too long",
)

#: Closed set of window-planning strategies (``extract.window.strategy``).
#: ``fixed`` is the W4 behaviour: a character budget stepped with overlap.
#: ``structural`` packs whole sections/table blocks and only overlaps inside an
#: oversized section.
WINDOW_STRATEGIES = ("fixed", "structural")

#: Default near-duplicate threshold for claim dedupe
#: (``extract.dedupe.similarity``). 1.0 means exact keys only; 0.95 merges
#: only values that differ by a character or two under the same predicate and
#: the same row/section identity.
DEFAULT_DEDUPE_SIMILARITY = 0.95


class ContextExceeded(RuntimeError):
    """The text cannot fit the served context; a sizing fault, not a network fault.

    Raised before a call when the single-pass input is over budget, and re-raised
    over a provider error whose text matches :data:`OVERFLOW_SIGNATURES`, so the
    recorded reason is ``context_exceeded`` instead of ``http_error``.
    """

    reason = CONTEXT_EXCEEDED


class ChunkedExtractError(RuntimeError):
    """Every window attempted in this pass failed; nothing was persisted.

    ``reason`` is ``chunk_failed:<n>`` with ``n`` = the number of failed
    windows; the per-window outcome rows carry the precise ``chunk_failed:<n>``
    code and underlying provider reason for each ordinal.
    """

    def __init__(self, failed: int, detail: str) -> None:
        self.reason = chunk_failed_code(failed)
        super().__init__(detail)


def chunk_failed_code(window_index: int) -> str:
    """The stable failure code for window ``window_index`` (1-based ordinal)."""
    return f"{CHUNK_FAILED_PREFIX}{window_index}"


def is_context_overflow(detail: str | None) -> bool:
    """Does this provider error text say the request did not fit the context?"""
    if not detail:
        return False
    lowered = detail.lower()
    return any(signature in lowered for signature in OVERFLOW_SIGNATURES)


def classify_failure(exc: BaseException) -> str:
    """One stable reason code for a failed model call (window or single pass).

    ``ProviderError.reason`` when present; ``context_exceeded`` when the error
    text matches an overflow signature regardless of the provider's reason;
    the exception class name as the last resort. Never ``http_error`` for a
    sizing fault.
    """
    if isinstance(exc, ContextExceeded):
        return CONTEXT_EXCEEDED
    reason = getattr(exc, "reason", None)
    if reason == CONTEXT_EXCEEDED or is_context_overflow(str(exc)):
        return CONTEXT_EXCEEDED
    return str(reason) if reason else type(exc).__name__


def estimate_input_tokens(*texts: str, chars_per_token: float) -> int:
    """Conservative token estimate: characters divided by ``chars_per_token``.

    Deliberately crude — it gates the single-pass decision, and an estimate
    that is slightly high only moves a document to the chunk path a few pages
    earlier. A precise tokenizer would add a model dependency to a module that
    must stay offline.
    """
    body = sum(len(text or "") for text in texts)
    if chars_per_token <= 0:
        return body
    return math.ceil(body / chars_per_token)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunk budget parameters (``config/models.yaml:chunking``).

    The sizing rule: of the served context, the output reservation
    (``output_tokens``, default the profile's ``max_tokens``) and the prompt
    headroom (``prompt_headroom_tokens``: system prompt, delimiters and
    guided-JSON instructions) are subtracted first; the remainder is the token
    budget one model call may carry. With a token counter the char budget is
    derived from the document's own measured chars/token; without one it uses
    the conservative ``chars_per_token`` fallback (default 2.0). Either way
    :func:`plan_windows` re-measures every window against the token budget and
    shrinks it when needed, so the budget is a hard guard, not an estimate.

    ``context_tokens`` is the smallest of the chunking block, the served
    ``FMD_MAX_MODEL_LEN`` (the server's ``-c``, divided by its ``-np`` slots)
    and the routed profile ceiling, so no budget can be larger than what one
    request is actually served. Without a served ``-c`` the profile ceiling is
    divided by the slot count instead (one request = one slot), so an absent
    env var can never silently budget a whole multi-slot context; an explicit
    chunking-block budget still lowers the result.
    """

    enabled: bool = True
    context_tokens: int = 65536
    output_tokens: int = 4096
    prompt_headroom_tokens: int = 2048
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
    overlap_tokens: int = 1024
    min_window_chars: int = 2000
    max_windows_per_document: int = 24
    #: ``fixed`` (W4 behaviour) or ``structural`` (pack whole sections/table
    #: blocks). ``structural`` is the configured default (DR-1); ``fixed`` stays
    #: selectable for replaying the W4 behaviour.
    window_strategy: str = "fixed"
    #: Hard guard on one window body (including overlap). ``None`` = the
    #: budget-derived ``window_chars``; a smaller value tightens every window.
    max_window_chars: int | None = None
    #: Near-duplicate threshold for claim dedupe. 1.0 = exact keys only;
    #: below 1.0 claims with the same predicate and location merge when their
    #: normalised values are at least this similar.
    dedupe_similarity: float = DEFAULT_DEDUPE_SIMILARITY
    #: ``auto`` | ``measured`` | ``estimated`` (``fmd.extract.tokens``).
    tokenizer: str = "auto"
    #: GGUF of the served model (``FMD_TOKENIZER_MODEL``) and the llama.cpp
    #: shared library (``FMD_LLAMA_CPP_LIB``). Empty = measured path unavailable.
    tokenizer_model: str | None = None
    tokenizer_lib: str | None = None
    #: context_exceeded recovery: how many times one failed window lineage may
    #: be split in half and retried before the failure is recorded.
    max_window_splits: int = 2

    def __post_init__(self) -> None:
        strategy = str(self.window_strategy).strip().lower()
        if strategy not in WINDOW_STRATEGIES:
            raise ValueError(
                f"unknown extract.window.strategy {self.window_strategy!r}; "
                f"expected one of {', '.join(WINDOW_STRATEGIES)}"
            )
        object.__setattr__(self, "window_strategy", strategy)
        if self.max_window_chars is not None and int(self.max_window_chars) < 1:
            raise ValueError("extract.window.max_window_chars must be >= 1 when set")
        similarity = float(self.dedupe_similarity)
        if not 0.0 <= similarity <= 1.0:
            raise ValueError("extract.dedupe.similarity must be between 0 and 1")
        object.__setattr__(self, "dedupe_similarity", similarity)
        policy = str(self.tokenizer).strip().lower()
        if policy not in TOKENIZER_POLICIES:
            raise ValueError(
                f"unknown chunking.tokenizer {self.tokenizer!r}; "
                f"expected one of {', '.join(TOKENIZER_POLICIES)}"
            )
        object.__setattr__(self, "tokenizer", policy)
        if float(self.chars_per_token) <= 0:
            raise ValueError("chunking.chars_per_token must be > 0")
        if int(self.max_window_splits) < 0:
            raise ValueError("chunking.max_window_splits must be >= 0")

    @classmethod
    def from_models(cls, models: Any, profile: Any = None) -> ChunkingConfig:
        """Read the extract-phase window/dedupe settings plus the chunk budget.

        Budgets live in ``models.chunking`` (``config/models.yaml:chunking``).
        ``extract.window.*``/``extract.dedupe.*`` are read from a top-level
        ``extract`` block when present, else from nested ``window``/``dedupe``
        blocks under ``chunking``, else from flat ``window_strategy``/
        ``dedupe_similarity`` keys. ``context_tokens`` is the SMALLEST of the
        chunking block (an operator may budget below the served ceiling),
        ``FMD_MAX_MODEL_LEN`` (the server's ``-c``, the only reliable statement
        of what is actually served) and the profile's declared ceiling,
        defaulting to 65536. The served ``-c`` is a TOTAL: llama.cpp's ``-np``
        slots split it evenly (``n_ctx_slot = -c / -np``) and one request is
        served by one slot, so it is divided by the local provider's slot
        count before it joins the minimum. A minimum, not a first match: a
        configured budget above what the server serves would silently defeat
        the hard token guard, so the served ceiling always wins. The chunking
        block is an explicit per-request budget: it may lower the ceiling,
        never raise it. When no served ``-c`` is known, the profile ceiling
        (or 65536) is split by the slot count instead of being handed whole to
        one request: a profile ceiling must fit the server's total, so
        ``ceiling / slots`` can never exceed what one slot serves. Assuming
        the whole ceiling is the bug that rejected documents as
        ``context_exceeded`` instead of chunking them.
        ``output_tokens`` prefers the chunking block, then the profile's
        ``max_tokens``.
        """
        raw = getattr(models, "chunking", None)
        raw = dict(raw) if isinstance(raw, Mapping) else {}
        extract = getattr(models, "extract", None)
        if isinstance(extract, Mapping):
            extract = dict(extract)
        elif extract is not None and hasattr(extract, "model_dump"):
            extract = dict(extract.model_dump())
        else:
            extract = {}
        window = _setting_block(extract, raw, "window")
        dedupe = _setting_block(extract, raw, "dedupe")
        slots = _served_slots(models)
        served = os.environ.get("FMD_MAX_MODEL_LEN")
        served_context: int | None = None
        if served not in (None, ""):
            try:
                served_context = int(served)
            except ValueError as exc:
                raise ValueError(f"FMD_MAX_MODEL_LEN must be an integer, got {served!r}") from exc
            # llama.cpp's -c is the TOTAL context: -np slots split it evenly
            # (n_ctx_slot = -c / -np) and one request is served by one slot.
            # Budgeting the total would size every window for a context no
            # single request can use (the measured context_exceeded failure:
            # -c 65536 with -np 2 serves 32768 per slot).
            served_context = max(1, served_context // slots)
        profile_ceiling = getattr(profile, "context_tokens", None)
        if served_context is not None:
            ceiling = served_context
            if profile_ceiling:
                ceiling = min(ceiling, int(profile_ceiling))
        else:
            # No served -c: still budget ONE slot. A profile ceiling must fit
            # the server's total, so splitting it by the slot count can never
            # exceed what a slot serves. The whole-ceiling assumption is what
            # rejected documents as context_exceeded while the server served
            # half of it.
            ceiling = max(1, (int(profile_ceiling) if profile_ceiling else 65536) // slots)
        # An explicit chunking budget is already per-request: it may lower the
        # ceiling, never raise it.
        budget = raw.get("context_tokens")
        context = min(int(budget), ceiling) if budget else ceiling
        output = raw.get("output_tokens") or getattr(profile, "max_tokens", None) or 4096
        max_window = window.get("max_window_chars", raw.get("max_window_chars"))
        return cls(
            enabled=bool(raw.get("enabled", True)),
            context_tokens=int(context),
            output_tokens=int(output),
            prompt_headroom_tokens=int(raw.get("prompt_headroom_tokens", 2048)),
            chars_per_token=float(raw.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN)),
            overlap_tokens=int(raw.get("overlap_tokens", 1024)),
            min_window_chars=int(raw.get("min_window_chars", 2000)),
            max_windows_per_document=int(raw.get("max_windows_per_document", 24)),
            window_strategy=str(window.get("strategy", raw.get("window_strategy", "fixed"))),
            max_window_chars=int(max_window) if max_window is not None else None,
            dedupe_similarity=float(
                dedupe.get(
                    "similarity",
                    raw.get("dedupe_similarity", DEFAULT_DEDUPE_SIMILARITY),
                )
            ),
            tokenizer=str(raw.get("tokenizer", "auto")),
            tokenizer_model=str(raw.get("tokenizer_model") or "") or None,
            tokenizer_lib=str(raw.get("tokenizer_lib") or "") or None,
            max_window_splits=int(raw.get("max_window_splits", 2)),
        )

    @property
    def usable_tokens(self) -> int:
        """Context minus output reservation minus prompt headroom (hard budget)."""
        return max(1, self.context_tokens - self.output_tokens - self.prompt_headroom_tokens)

    @property
    def window_chars(self) -> int:
        """Maximum canonical-text body one model call may carry (estimate)."""
        return max(1, int(self.usable_tokens * self.chars_per_token))

    @property
    def overlap_chars(self) -> int:
        """Characters duplicated between consecutive windows (~1 page)."""
        return max(0, round(self.overlap_tokens * self.chars_per_token))

    @property
    def guarded_window_chars(self) -> int:
        """The effective per-window hard guard (``max_window_chars`` or budget)."""
        if self.max_window_chars is None:
            return self.window_chars
        return max(1, min(self.window_chars, int(self.max_window_chars)))

    def token_counter(self) -> TokenCounter:
        """Resolve the configured counter (measured or conservative estimate)."""
        return resolve_token_counter(
            self.tokenizer,
            model_path=self.tokenizer_model,
            lib_path=self.tokenizer_lib,
            chars_per_token=self.chars_per_token,
        )

    def window_chars_for(self, text: str, counter: TokenCounter | None = None) -> int:
        """Char budget for ``text``: measured chars/token when available.

        The measured ratio is the document's own (one full count), so a table
        heavy or token dense report gets proportionally smaller windows instead
        of the corpus median. The token guard in :func:`plan_windows` stays the
        hard bound; this only makes the plan efficient.
        """
        if counter is None:
            return self.window_chars
        ratio = float(self.chars_per_token)
        if counter.source == "measured" and text:
            tokens = counter.count(text)
            if tokens > 0:
                ratio = len(text) / tokens
        return max(1, int(self.usable_tokens * ratio))

    def overlap_chars_for(self, window_chars: int) -> int:
        """Overlap for a window budget, keeping ``overlap_tokens`` proportional."""
        ratio = window_chars / max(1, self.usable_tokens)
        return max(0, round(self.overlap_tokens * ratio))

    def fits(self, text: str, counter: TokenCounter | None = None) -> bool:
        """Can this text be extracted in the existing single pass?"""
        if counter is not None:
            return counter.count(text) <= self.usable_tokens
        return len(text) <= self.window_chars


def _setting_block(
    extract: Mapping[str, Any], raw: Mapping[str, Any], name: str
) -> Mapping[str, Any]:
    """Nested ``extract.<name>`` wins over ``chunking.<name>``; else empty."""
    for owner in (extract, raw):
        block = owner.get(name)
        if isinstance(block, Mapping):
            return block
    return {}


def _served_slots(models: Any) -> int:
    """How many requests the local server serves at once (llama.cpp ``-np``).

    The live ``FMD_PARALLEL_SLOTS`` wins when set: the size-aware scheduler
    pins it while it reconfigures the server per document group, so a phase
    served by one slot budgets the whole context instead of a stale registry
    default. Otherwise the local provider's ``max_concurrency`` IS the slot
    count (``config/models.yaml``: ``${FMD_PARALLEL_SLOTS:-2}``, the same
    variable ``scripts/serve_local.sh`` passes to ``-np``), so the chunker
    reads the registry value instead of duplicating the default. No local
    provider (a test double, a hosted-only registry) means one slot.
    """
    raw = os.environ.get("FMD_PARALLEL_SLOTS")
    if raw not in (None, ""):
        try:
            return max(1, int(raw))
        except ValueError as exc:
            raise ValueError(f"FMD_PARALLEL_SLOTS must be an integer, got {raw!r}") from exc
    providers = getattr(models, "providers", None)
    local = providers.get("local") if isinstance(providers, Mapping) else None
    return max(1, int(getattr(local, "max_concurrency", 1) or 1))


# --------------------------------------------------------------------------- windows


@dataclass(frozen=True)
class TextWindow:
    """One verbatim slice of the canonical text, with its absolute offsets.

    ``char_start``/``char_end`` are global canonical offsets (end exclusive);
    ``core_start``/``core_end`` bound the region this window alone owns — the
    overlap that precedes the core is shared with the previous window. ``pages``
    lists every page the slice touches (including overlap), ``core_pages`` only
    the pages of the owned region, so page accounting never double-counts.
    """

    index: int
    char_start: int
    char_end: int
    core_start: int
    core_end: int
    text: str
    pages: tuple[int, ...] = ()
    core_pages: tuple[int, ...] = ()
    #: Measured tokens of ``text`` when a token counter planned this window.
    tokens: int | None = None

    @property
    def length(self) -> int:
        return self.char_end - self.char_start


@dataclass(frozen=True)
class WindowPlan:
    """A deterministic window plan over one canonical text."""

    windows: tuple[TextWindow, ...]
    window_chars: int
    overlap_chars: int
    total_chars: int
    pages_total: int
    pages_covered: int
    truncated: bool
    #: ``fixed`` or ``structural`` (recorded in the extraction structure).
    strategy: str = "fixed"
    #: Cuts that landed exactly on a section start or a table edge (structural).
    structural_cuts: int = 0
    #: Protected table spans the planner kept whole (structural).
    protected_spans: int = 0
    #: Protected spans larger than the guard that had to be split (structural).
    split_structures: int = 0
    #: Hard token budget each window was measured against (``None`` when no
    #: token counter planned this plan).
    token_budget: int | None = None
    #: ``measured`` | ``estimated`` | ``none``: where the token sizes came from.
    token_source: str = "none"
    #: Largest measured window body (0 when unmeasured).
    max_window_tokens: int = 0

    @property
    def window_count(self) -> int:
        return len(self.windows)


@dataclass(frozen=True)
class ChunkResume:
    """What a previous chunked run left unfinished, from its structure JSON.

    ``completed`` is keyed by ``(char_start, char_end)`` — never by window
    index — so a config change between runs cannot mistake one window for
    another. ``known`` holds the dedupe keys of every claim the prior run
    stored, so a retried window that re-quotes an overlap fact does not emit
    the claim a second time. ``has_failures`` is what makes a rerun a resume
    instead of a skip: it is set when the prior run left work undone — a
    failed window, or coverage the window cap never reached (ARCH-13:
    ``budget_exhausted``/``incomplete`` summaries have no failed row, yet a
    rerun must still read the missing tail instead of skipping forever).
    ``incomplete`` records the coverage half of that specifically.
    """

    prior_extraction_id: int
    completed: Mapping[tuple[int, int], Mapping[str, Any]]
    known: tuple[set, set]
    has_failures: bool = False
    incomplete: bool = False

    @property
    def resumable(self) -> bool:
        """Whether a rerun must resume this prior run rather than skip it."""
        return self.has_failures or self.incomplete

    def completed_row(self, window: TextWindow) -> Mapping[str, Any] | None:
        return self.completed.get((window.char_start, window.char_end))


def _pages_for(page_map: Sequence[Any], start: int, end: int) -> tuple[int, ...]:
    """Page numbers whose char span intersects ``[start, end)``."""
    pages: list[int] = []
    for span in page_map or ():
        span_start = getattr(span, "char_start", None)
        span_end = getattr(span, "char_end", None)
        page = getattr(span, "page", None)
        if span_start is None or span_end is None or page is None:
            continue
        if span_start < end and span_end > start:
            pages.append(int(page))
    return tuple(pages)


def _cut_before(
    text: str,
    target: int,
    *,
    page_zone: int,
    line_zone: int,
    heading_starts: Sequence[int] = (),
) -> int:
    """Move a character-budget cut back to the latest structural boundary.

    W8: a heading start inside the look-back zone wins first — a window that
    ends exactly where a section begins carries one coherent breadcrumb and
    never splits a section's opening lines from their heading. Section starts
    are line starts by construction (each heading is its own acquisition
    block). Page boundary next (a blank-line separated block), then a single
    newline, then the raw budget cut. A cut inside a sentence would let the
    model quote a half sentence; a page-aligned cut keeps table rows and their
    labels together and makes the overlap zone a real safety margin. When a
    section is larger than the budget no heading falls inside the zone and the
    page/line fallback splits inside it — the section's breadcrumb simply
    repeats on every window that covers it.
    """
    best_heading = -1
    for start in heading_starts:
        if target - page_zone <= start <= target and (start == 0 or text[start - 1] == "\n"):
            best_heading = max(best_heading, start)
    if best_heading > 0:
        return best_heading
    page = text.rfind("\n\n", max(0, target - page_zone), target)
    if page != -1:
        return page + 2
    line = text.rfind("\n", max(0, target - line_zone), target)
    if line != -1:
        return line + 1
    return target


def _start_at_line(text: str, start: int, limit: int) -> int:
    """Move a window start forward to a line start, staying inside the overlap."""
    if start <= 0 or start >= limit:
        return start
    if text[start - 1] == "\n":
        return start
    line = text.find("\n", start, limit)
    if line != -1 and line + 1 <= limit:
        return line + 1
    return start


def plan_windows(
    text: str,
    *,
    window_chars: int,
    overlap_chars: int,
    max_windows: int,
    min_window_chars: int = 1,
    page_map: Sequence[Any] = (),
    section_starts: Sequence[int] = (),
    strategy: str = "fixed",
    max_window_chars: int | None = None,
    protected_spans: Sequence[tuple[int, int]] = (),
    token_budget: int | None = None,
    token_counter: TokenCounter | None = None,
) -> WindowPlan:
    """Split canonical text into verbatim, boundary-aligned windows.

    Deterministic: the same text and parameters produce the same plan, which is
    what resume (skipping windows a prior run completed) relies on. Windows are
    capped at ``max_windows``; when the cap stops the plan with text still
    uncovered, ``truncated`` is ``True`` and ``pages_covered`` < ``pages_total``
    — the caller must report ``chunk_budget_exhausted`` rather than continue
    silently.

    ``section_starts`` (W8) are the outline's heading offsets. With the default
    ``fixed`` strategy a cut merely prefers a heading boundary inside the
    look-back zone; with ``structural`` the planner packs whole sections and
    cuts at section starts, overlapping only inside a section that is larger
    than the budget. ``protected_spans`` (table blocks with header and caption)
    are never split by the structural strategy unless they exceed
    ``max_window_chars``, in which case the split is counted on the plan.
    Every window remains ``text[start:end]`` verbatim: strategy changes the
    slicing, never the text.

    ``token_counter`` + ``token_budget`` enforce a hard token ceiling: each
    window body (overlap included) is measured and shrunk to the largest
    fitting prefix before it is emitted. ``token_source`` records whether the
    counter was the served tokenizer (``measured``) or the conservative
    fallback (``estimated``). Without a counter the char budget is the only
    bound, exactly as before.

    A tail shorter than ``min_window_chars`` is merged into the previous window
    instead of becoming a stub call (only when the merge still fits the token
    budget), and the overlap is clamped to half a window so a misconfigured
    overlap can never make a window larger than the budget it was sized from.
    """
    name = str(strategy).strip().lower()
    if name not in WINDOW_STRATEGIES:
        raise ValueError(
            f"unknown window strategy {strategy!r}; expected one of {', '.join(WINDOW_STRATEGIES)}"
        )
    if name == "structural":
        return _plan_structural_windows(
            text,
            window_chars=window_chars,
            overlap_chars=overlap_chars,
            max_windows=max_windows,
            min_window_chars=min_window_chars,
            page_map=page_map,
            section_starts=section_starts,
            max_window_chars=max_window_chars,
            protected_spans=protected_spans,
            token_budget=token_budget,
            token_counter=token_counter,
        )
    return _plan_fixed_windows(
        text,
        window_chars=window_chars,
        overlap_chars=overlap_chars,
        max_windows=max_windows,
        min_window_chars=min_window_chars,
        page_map=page_map,
        section_starts=section_starts,
        token_budget=token_budget,
        token_counter=token_counter,
    )


def _plan_fixed_windows(
    text: str,
    *,
    window_chars: int,
    overlap_chars: int,
    max_windows: int,
    min_window_chars: int,
    page_map: Sequence[Any],
    section_starts: Sequence[int],
    token_budget: int | None = None,
    token_counter: TokenCounter | None = None,
) -> WindowPlan:
    """The W4 strategy: a character budget stepped with overlap (unchanged)."""
    total = len(text)
    limit = max(1, max_windows)
    window_chars = max(1, window_chars)
    zone = min(max(0, overlap_chars), window_chars // 2)
    line_zone = max(1, min(window_chars, 2000))
    headings = tuple(sorted({int(start) for start in section_starts if 0 < int(start) < total}))
    windows: list[TextWindow] = []
    prev_cut = 0
    truncated = False
    while True:
        # The budget bounds the whole window body, overlap included, so the
        # furthest a call may reach is measured from the window start.
        start = 0 if not windows else _start_at_line(text, max(0, prev_cut - zone), prev_cut)
        target = start + window_chars
        if target >= total:
            end = _bounded_end(text, start, total, token_counter, token_budget)
            if end <= prev_cut and start < prev_cut:
                start = prev_cut
                end = _bounded_end(text, start, total, token_counter, token_budget)
            if end <= prev_cut:
                raise ContextExceeded(
                    f"no window fits the {token_budget}-token budget at offset {prev_cut}; "
                    "raise the context budget or lower prompt_headroom_tokens/output_tokens"
                )
            windows.append(
                _make_window(
                    text,
                    len(windows) + 1,
                    start=start,
                    end=end,
                    core_start=prev_cut,
                    page_map=page_map,
                    token_counter=token_counter,
                )
            )
            if end >= total:
                break
            # The tail alone exceeds the token budget: the plan must continue
            # from this cut instead of ending with an oversized window.
            prev_cut = end
            if len(windows) >= limit:
                truncated = prev_cut < total
                break
            continue
        cut = _cut_before(
            text,
            target,
            page_zone=max(1, zone),
            line_zone=line_zone,
            heading_starts=headings,
        )
        if total - cut < max(1, min_window_chars):
            merged = _bounded_end(text, start, total, token_counter, token_budget)
            if merged >= total:
                windows.append(
                    _make_window(
                        text,
                        len(windows) + 1,
                        start=start,
                        end=total,
                        core_start=prev_cut,
                        page_map=page_map,
                        token_counter=token_counter,
                    )
                )
                break
            # Merging the tail would overflow the token budget: keep the cut.
        end = _bounded_end(text, start, cut, token_counter, token_budget)
        if end <= prev_cut and start < prev_cut:
            # The overlap prefix alone is over budget: retry without it.
            start = prev_cut
            end = _bounded_end(text, start, cut, token_counter, token_budget)
        if end <= prev_cut:
            raise ContextExceeded(
                f"no window fits the {token_budget}-token budget at offset {prev_cut}; "
                "raise the context budget or lower prompt_headroom_tokens/output_tokens"
            )
        windows.append(
            _make_window(
                text,
                len(windows) + 1,
                start=start,
                end=end,
                core_start=prev_cut,
                page_map=page_map,
                token_counter=token_counter,
            )
        )
        prev_cut = end
        if len(windows) >= limit:
            truncated = prev_cut < total
            break
    core_pages: set[int] = set()
    for window in windows:
        core_pages.update(window.core_pages)
    return WindowPlan(
        windows=tuple(windows),
        window_chars=window_chars,
        overlap_chars=zone,
        total_chars=total,
        pages_total=len(_pages_for(page_map, 0, max(total, 1))),
        pages_covered=len(core_pages),
        truncated=truncated,
        strategy="fixed",
        token_budget=token_budget,
        token_source=(token_counter.source if token_counter is not None else "none"),
        max_window_tokens=max((window.tokens or 0 for window in windows), default=0),
    )


def _plan_structural_windows(
    text: str,
    *,
    window_chars: int,
    overlap_chars: int,
    max_windows: int,
    min_window_chars: int,
    page_map: Sequence[Any],
    section_starts: Sequence[int],
    max_window_chars: int | None,
    protected_spans: Sequence[tuple[int, int]],
    token_budget: int | None = None,
    token_counter: TokenCounter | None = None,
) -> WindowPlan:
    """Pack whole structural units; overlap only inside an oversized section.

    A unit is a section (from the outline) or a protected table span. The
    planner walks forward, taking every whole unit that fits the guard, and
    cuts at the next structural boundary. When one section alone exceeds the
    guard it is split at a page/line boundary with the usual overlap; a table
    forced past the guard is split at a row boundary and counted
    (``split_structures``) so the guard case is visible, never silent.
    """
    total = len(text)
    limit = max(1, max_windows)
    budget = max(1, window_chars)
    guard = budget if max_window_chars is None else max(1, min(budget, int(max_window_chars)))
    zone = min(max(0, overlap_chars), guard // 2)
    line_zone = max(1, min(guard, 2000))
    minimum = max(1, min_window_chars)
    headings = tuple(sorted({int(start) for start in section_starts if 0 < int(start) < total}))
    protections = merge_ranges(
        (max(0, int(start)), min(total, int(end))) for start, end in protected_spans
    )
    windows: list[TextWindow] = []
    prev_cut = 0
    start = 0
    truncated = False
    structural_cuts = 0
    split_structures = 0
    while prev_cut < total:
        # The guard bounds the whole window body, so the furthest a call may
        # reach is measured from the window start (which may sit in the
        # overlap), not from the core start.
        target = min(total, start + guard)
        if target >= total:
            cut = total
        else:
            cut, kind = _structural_cut(
                text,
                prev_cut,
                target,
                headings,
                protections,
                minimum=minimum,
                zone=zone,
                line_zone=line_zone,
            )
            if kind == "table_split":
                split_structures += 1
        # Hard guard on the whole window body, overlap included.
        if cut - start > guard:
            cut = _cut_before(text, start + guard, page_zone=max(1, zone), line_zone=line_zone)
            if cut <= start:
                cut = start + guard
            cut = min(cut, total)
        if total - cut < minimum and total - start <= guard:
            cut = total
        if cut <= prev_cut:
            cut = min(total, prev_cut + guard)
        boundary = _is_structural_boundary(prev_cut, headings, protections)
        end = _bounded_end(text, start, cut, token_counter, token_budget)
        if end <= prev_cut and start < prev_cut:
            # The overlap prefix alone is over budget: retry without it.
            start = prev_cut
            end = _bounded_end(text, start, cut, token_counter, token_budget)
        if end <= prev_cut:
            raise ContextExceeded(
                f"no window fits the {token_budget}-token budget at offset {prev_cut}; "
                "raise the context budget or lower prompt_headroom_tokens/output_tokens"
            )
        windows.append(
            _make_window(
                text,
                len(windows) + 1,
                start=start,
                end=end,
                core_start=prev_cut,
                page_map=page_map,
                token_counter=token_counter,
            )
        )
        if prev_cut > 0 and boundary:
            structural_cuts += 1
        prev_cut = end
        if prev_cut >= total:
            break
        if len(windows) >= limit:
            truncated = True
            break
        start = (
            prev_cut
            if _is_structural_boundary(prev_cut, headings, protections)
            else _start_at_line(text, max(0, prev_cut - zone), prev_cut)
        )
    core_pages: set[int] = set()
    for window in windows:
        core_pages.update(window.core_pages)
    return WindowPlan(
        windows=tuple(windows),
        window_chars=guard,
        overlap_chars=zone,
        total_chars=total,
        pages_total=len(_pages_for(page_map, 0, max(total, 1))),
        pages_covered=len(core_pages),
        truncated=truncated,
        strategy="structural",
        structural_cuts=structural_cuts,
        protected_spans=len(protections),
        split_structures=split_structures,
        token_budget=token_budget,
        token_source=(token_counter.source if token_counter is not None else "none"),
        max_window_tokens=max((window.tokens or 0 for window in windows), default=0),
    )


def _structural_cut(
    text: str,
    start: int,
    target: int,
    headings: Sequence[int],
    protections: Sequence[tuple[int, int]],
    *,
    minimum: int,
    zone: int,
    line_zone: int,
) -> tuple[int, str]:
    """The best cut in ``(start, target]``: latest whole section, then lines.

    Returns ``(cut, kind)`` where kind is ``section`` (cut at a heading),
    ``table`` (backed off to a table start), ``table_split`` (the window began
    inside a table that crosses the guard), ``overlap`` (line/page boundary
    inside a section) or ``budget`` (raw budget).
    """
    heading: int | None = None
    for value in headings:
        if value > target:
            break
        if value >= start + minimum:
            heading = value
    if heading is not None:
        cut, kind = heading, "section"
    else:
        cut = _cut_before(text, target, page_zone=max(1, zone), line_zone=line_zone)
        kind = "overlap"
        if cut <= start:
            cut, kind = target, "budget"
    for atom_start, atom_end in protections:
        if atom_end <= cut:
            continue
        if atom_start >= cut:
            break
        # The cut is strictly inside this protected table block.
        if atom_start > start:
            cut, kind = atom_start, "table"
        else:
            cut = _cut_before(text, target, page_zone=max(1, zone), line_zone=line_zone)
            if cut <= start:
                cut = target
            kind = "table_split"
        break
    return cut, kind


def _is_structural_boundary(
    offset: int, headings: Sequence[int], protections: Sequence[tuple[int, int]]
) -> bool:
    """Is ``offset`` a section start or a table edge (so no overlap is needed)?"""
    if offset <= 0:
        return True
    if offset in headings:
        return True
    return any(offset in (start, end) for start, end in protections)


def table_spans(
    text: str,
    tables: Iterable[Any],
    page_map: Sequence[Any] = (),
) -> tuple[tuple[int, int], ...]:
    """Locate printed table blocks in the canonical text.

    Walks each table's non-empty cells in row-major order with ``str.find`` from
    the previous table's end (bounded to the table's page when the page map
    knows it), so a repeated cell value cannot anchor a later table to an
    earlier one. The span starts at the caption when it is printed just before
    the cells, and always covers whole lines. When the cells cannot be located
    in order the table's page (when known) is protected instead; when neither
    is possible the table is skipped rather than guessed. Over-protecting only
    costs packing efficiency; under-protecting could split a table from its
    header, so every ambiguous case resolves to the wider span.
    """
    total = len(text)
    pages: dict[int, tuple[int, int]] = {}
    for span in page_map or ():
        page = getattr(span, "page", None)
        span_start = getattr(span, "char_start", None)
        span_end = getattr(span, "char_end", None)
        if page is not None and isinstance(span_start, int) and isinstance(span_end, int):
            pages[int(page)] = (span_start, span_end)
    spans: list[tuple[int, int]] = []
    cursor = 0
    for table in tables or ():
        rows = getattr(table, "rows", None) or ()
        cells = [str(cell) for row in rows for cell in row if str(cell).strip()]
        if not cells:
            continue
        page = getattr(table, "page", None)
        low, high = pages.get(page, (cursor, total)) if page is not None else (cursor, total)
        low = max(cursor, low)
        high = min(total, high)
        located = _ordered_cell_span(text, cells, low, high) if high > low else None
        if located is None:
            if page is not None and page in pages and pages[page][1] > max(cursor, pages[page][0]):
                start, end = max(cursor, pages[page][0]), pages[page][1]
            else:
                continue
        else:
            start, end = located
            caption = getattr(table, "caption", None)
            if caption:
                position = text.rfind(str(caption), low, start)
                if position != -1:
                    start = position
        start = text.rfind("\n", 0, start) + 1
        newline = text.find("\n", end)
        end = total if newline == -1 else newline
        if end > start:
            spans.append((start, end))
            cursor = end
    return merge_ranges(spans)


def _ordered_cell_span(
    text: str, cells: Sequence[str], low: int, high: int
) -> tuple[int, int] | None:
    """Span from the first to the last cell when all appear in order in [low, high)."""
    position = low
    start = -1
    end = -1
    for cell in cells:
        found = text.find(cell, position, high)
        if found == -1:
            return None
        if start < 0:
            start = found
        end = found + len(cell)
        position = end
    if start < 0 or end <= start:
        return None
    return start, end


def _make_window(
    text: str,
    index: int,
    *,
    start: int,
    end: int,
    core_start: int,
    page_map: Sequence[Any],
    token_counter: TokenCounter | None,
) -> TextWindow:
    window = _window(text, index, start=start, end=end, core_start=core_start, page_map=page_map)
    if token_counter is None:
        return window
    return replace(window, tokens=token_counter.count(window.text))


def _bounded_end(
    text: str,
    start: int,
    end: int,
    token_counter: TokenCounter | None,
    token_budget: int | None,
) -> int:
    """Largest boundary-aligned ``end' <= end`` whose tokens fit the budget.

    The hard guard behind every window: a plan may never emit a body that can
    exceed the served token budget. Proportional shrinking converges in a few
    measured steps; a final binary search handles tokenizer quirks where the
    proportional estimate overshoots. Raises :class:`ContextExceeded` when even
    one character cannot fit (a sizing misconfiguration, never a silent
    oversized window).
    """
    if token_counter is None or token_budget is None or end <= start:
        return end
    budget = max(1, int(token_budget))
    count = token_counter.count(text[start:end])
    guard = 0
    while count > budget and end - start > 1 and guard < 8:
        scaled = max(1, int((end - start) * budget / count * 0.95))
        candidate = start + min(scaled, end - start - 1)
        snapped = _cut_before(
            text,
            candidate,
            page_zone=max(1, min(500, candidate - start)),
            line_zone=max(1, min(2000, candidate - start)),
        )
        end = snapped if start < snapped < end else candidate
        count = token_counter.count(text[start:end])
        guard += 1
    if count <= budget:
        return end
    low, high, best = start + 1, end, start + 1
    while low <= high:
        middle = (low + high) // 2
        if token_counter.count(text[start:middle]) <= budget:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    if token_counter.count(text[start:best]) > budget:
        raise ContextExceeded(
            f"a single character at offset {start} exceeds the {budget}-token window budget"
        )
    return best


def merge_ranges(ranges: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Sorted, non-overlapping union of ``(start, end)`` ranges."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted((int(s), int(e)) for s, e in ranges if int(e) > int(s)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def uncovered_ranges(
    covered: Iterable[tuple[int, int]], start: int, end: int
) -> tuple[tuple[int, int], ...]:
    """Gaps of ``covered`` inside ``[start, end)`` (what a run did not read)."""
    gaps: list[tuple[int, int]] = []
    cursor = max(0, int(start))
    limit = int(end)
    for span_start, span_end in merge_ranges(covered):
        if span_end <= cursor:
            continue
        if span_start >= limit:
            break
        if span_start > cursor:
            gaps.append((cursor, min(span_start, limit)))
        cursor = max(cursor, min(span_end, limit))
        if cursor >= limit:
            break
    if cursor < limit:
        gaps.append((cursor, limit))
    return tuple(gap for gap in gaps if gap[1] > gap[0])


def _nearest_boundary(text: str, token: str, low: int, high: int, target: int) -> int:
    """Offset just past the ``token`` boundary nearest ``target`` in ``[low, high)``.

    Searching backwards from ``target`` for the start and forwards for the end
    and keeping the closer of the two is what makes a split balanced: the
    plain ``rfind`` over the whole band snaps to its upper edge and can leave
    one child 60% of the parent, which then overflows again and burns a retry.
    Returns ``-1`` when the band holds no boundary.
    """
    before = text.rfind(token, low, min(high, target))
    after = text.find(token, max(low, target), high)
    candidates = [position + len(token) for position in (before, after) if position != -1]
    if not candidates:
        return -1
    return min(candidates, key=lambda position: abs(position - target))


def split_window(
    text: str,
    window: TextWindow,
    *,
    first_index: int,
    page_map: Sequence[Any] = (),
    token_counter: TokenCounter | None = None,
) -> tuple[TextWindow, TextWindow] | None:
    """Halve a failed window at a paragraph boundary (bounded overflow recovery).

    The two children partition the parent's core range exactly (the left child
    keeps the parent's overlap prefix), so their cores tile what the parent
    owned and page accounting never double-counts. The cut is the paragraph
    boundary nearest the core midpoint (a line boundary when no paragraph edge
    is in the band), so both children are as close to half as the text allows.
    Returns ``None`` when the window cannot be halved into two non-empty cores.
    """
    start, end = window.char_start, window.char_end
    core_start, core_end = window.core_start, window.core_end
    if end - start < 2 or core_end - core_start < 2:
        return None
    midpoint = (core_start + core_end) // 2
    band = max(1, (core_end - core_start) // 8)
    low = max(start + 1, midpoint - band)
    high = min(end - 1, midpoint + band)
    boundary = -1
    if high > low:
        boundary = _nearest_boundary(text, "\n\n", low, high, midpoint)
        if boundary == -1:
            boundary = _nearest_boundary(text, "\n", low, high, midpoint)
    middle = boundary if start < boundary < end else midpoint
    if not core_start < middle < core_end:
        if not core_start < midpoint < core_end:
            return None
        middle = midpoint
    left = _window(
        text, first_index, start=start, end=middle, core_start=core_start, page_map=page_map
    )
    right = _window(
        text, first_index + 1, start=middle, end=end, core_start=middle, page_map=page_map
    )
    if token_counter is not None:
        left = replace(left, tokens=token_counter.count(left.text))
        right = replace(right, tokens=token_counter.count(right.text))
    return left, right


def _window(
    text: str,
    index: int,
    *,
    start: int,
    end: int,
    core_start: int,
    page_map: Sequence[Any],
) -> TextWindow:
    return TextWindow(
        index=index,
        char_start=start,
        char_end=end,
        core_start=core_start,
        core_end=end,
        text=text[start:end],
        pages=_pages_for(page_map, start, end),
        core_pages=_pages_for(page_map, core_start, end),
    )


# --------------------------------------------------------------------------- offsets


_OFFSET_QUALIFIER_KEYS = (
    "context_char_start",
    "context_char_end",
    "row_char_start",
    "row_char_end",
    "scope_char_start",
    "scope_char_end",
)


def to_absolute_offsets(claim: Any, offset: int) -> Any:
    """Shift window-relative spans by the window's absolute start.

    The window is a verbatim slice of the canonical text, so adding
    ``offset`` (= ``window.char_start``) lands the span on exactly the
    characters the model quoted; bbox and page projection
    (``fmd/acquire/canonical.py``) then consume the shifted span unchanged.
    Row and context spans in the qualifier shift with it — they point into the
    same canonical text.
    """
    if offset <= 0:
        return claim
    updates: dict[str, Any] = {
        "char_start": int(claim.char_start) + offset,
        "char_end": int(claim.char_end) + offset,
    }
    qualifier = getattr(claim, "qualifier", None)
    if isinstance(qualifier, Mapping):
        patched = dict(qualifier)
        for key in _OFFSET_QUALIFIER_KEYS:
            value = patched.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                patched[key] = value + offset
        updates["qualifier"] = patched
    return claim.model_copy(update=updates)


def shift_outcome(outcome: Mapping[str, Any], offset: int) -> dict[str, Any]:
    """Shift one per-field outcome dict's spans to absolute offsets."""
    shifted = dict(outcome)
    if offset <= 0:
        return shifted
    for key in ("char_start", "char_end"):
        value = shifted.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            shifted[key] = value + offset
    return shifted


# --------------------------------------------------------------------------- dedupe


def _normalised_value(value: Any) -> str:
    """Canonical string for value comparison (NFKC, grouping commas, quotes)."""
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, int | float):
        return f"{float(value):g}"
    normalised, _ = canonicalise(str(value))
    return normalised or str(value)


def _row_context(qualifier: Any) -> tuple[str, ...] | None:
    """The location a claim was attributed to, strongest identity first.

    ``(table_index, row_index)`` when the resolver located the table row, the
    row label when only the label is known, else the model's ``context`` quote.
    Two claims with the same value and the same row context are the same fact;
    identical values in different rows are not.

    W7 span-scope adds the section identity: a claim resolved under a printed
    heading carries ``resolution_scope: section`` plus the heading and its
    page, and the same value re-quoted in an overlapping window inside the
    **same** section is the same fact. The page number is part of the key: the
    same predicate/value on different pages is genuine per-page repetition (a
    running header, a fee line repeated per page) and must stay two claims.
    """
    if not isinstance(qualifier, Mapping):
        return None
    row = qualifier.get("row")
    if isinstance(row, Mapping):
        table = row.get("table_index")
        index = row.get("row_index")
        if isinstance(table, int) and isinstance(index, int):
            return ("row", str(table), str(index))
        label = row.get("row_label")
        if label:
            return ("label", _normalised_value(label))
    context = qualifier.get("context_quote")
    if context:
        return ("context", _normalised_value(context))
    heading = qualifier.get("section_heading")
    if qualifier.get("resolution_scope") == "section" and heading:
        page = qualifier.get("scope_page_no")
        return ("section", str(page) if isinstance(page, int) else "-", _normalised_value(heading))
    return None


def claim_dedupe_keys(claim: Any) -> tuple[tuple[Any, ...], tuple[Any, ...] | None]:
    """The dedupe identity of one claim.

    Primary key: ``(predicate, char_start, char_end)`` — the same span
    recovered from two overlapping windows. Secondary key:
    ``(predicate, normalised value, row context)`` — the same fact re-quoted
    with slightly different spans across windows. ``None`` when the claim
    carries no row context, in which case only the span key applies.
    """
    span = (str(claim.predicate), int(claim.char_start), int(claim.char_end))
    context = _row_context(getattr(claim, "qualifier", None))
    if context is None:
        return span, None
    value = _normalised_value(getattr(claim, "value", None))
    return span, (str(claim.predicate), value, *context)


def claim_keys_record(claim: Any) -> dict[str, Any]:
    """Serialisable dedupe keys, stored per window for resume-time exclusion."""
    span_key, context_key = claim_dedupe_keys(claim)
    return {
        "predicate": str(claim.predicate),
        "value": claim.value,
        "quote": getattr(claim, "quote", None),
        "char_start": int(claim.char_start),
        "char_end": int(claim.char_end),
        "span_key": list(span_key),
        "context_key": list(context_key) if context_key is not None else None,
    }


def _claim_location(claim: Any) -> tuple[Any, ...] | None:
    """Predicate + location, without the value, for near-duplicate comparison.

    Same shape as the location part of the context key: a claim can only be a
    near-duplicate when it was attributed to the same table row, row label,
    context quote or section identity. No location ⇒ never fuzzy-merged.
    """
    context = _row_context(getattr(claim, "qualifier", None))
    if context is None:
        return None
    return (str(claim.predicate), *context)


def _claim_value_text(claim: Any) -> str:
    return _normalised_value(getattr(claim, "value", None))


def _value_similarity(left: str, right: str) -> float:
    """Deterministic [0, 1] ratio between two normalised value strings."""
    if left == right:
        return 1.0
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def _checked_similarity(similarity: float) -> float:
    value = float(similarity)
    if not 0.0 <= value <= 1.0:
        raise ValueError("dedupe similarity must be between 0 and 1")
    return value


def _prior_locations(contexts: Iterable[Any]) -> dict[tuple[Any, ...], list[str]]:
    """Prior context keys grouped by predicate+location, keeping their values."""
    by_location: dict[tuple[Any, ...], list[str]] = {}
    for key in contexts:
        if not isinstance(key, tuple) or len(key) < 2:
            continue
        by_location.setdefault((key[0], *key[2:]), []).append(str(key[1]))
    return by_location


def dedupe_claims(claims: Sequence[Any], *, similarity: float = 1.0) -> tuple[list[Any], int]:
    """Merge duplicate claims from overlapping windows; keep the strongest copy.

    Exact keys always merge: the same span, or the same predicate + normalised
    value + location. When ``similarity`` is below 1.0, a claim also merges with
    one that shares its predicate and location but whose normalised value is at
    least that similar (``extract.dedupe.similarity``). This is claim dedupe
    only: the published claim keeps its own verbatim quote and span.

    A later duplicate never inserts a new row: it either replaces the incumbent
    (strictly higher confidence — a window with more context resolved the same
    fact better) or is dropped. Order is first appearance, so output is
    deterministic for the same input. Returns ``(claims, dropped_count)``.
    """
    threshold = _checked_similarity(similarity)
    kept: list[Any] = []
    by_span: dict[tuple[Any, ...], int] = {}
    by_context: dict[tuple[Any, ...], int] = {}
    by_location: dict[tuple[Any, ...], list[int]] = {}
    dropped = 0
    for claim in claims:
        span_key, context_key = claim_dedupe_keys(claim)
        location = _claim_location(claim)
        match = by_span.get(span_key)
        if match is None and context_key is not None:
            match = by_context.get(context_key)
        if match is None and threshold < 1.0 and location is not None:
            value = _claim_value_text(claim)
            match = next(
                (
                    index
                    for index in by_location.get(location, ())
                    if _value_similarity(value, _claim_value_text(kept[index])) >= threshold
                ),
                None,
            )
        if match is not None:
            dropped += 1
            incumbent = kept[match]
            if float(getattr(claim, "confidence", 0.0)) > float(
                getattr(incumbent, "confidence", 0.0)
            ):
                kept[match] = claim
            continue
        kept.append(claim)
        index = len(kept) - 1
        by_span[span_key] = index
        if context_key is not None:
            by_context.setdefault(context_key, index)
        if location is not None:
            by_location.setdefault(location, []).append(index)
    return kept, dropped


def dedupe_identical_claims(claims: Sequence[Any]) -> tuple[list[Any], int]:
    """Collapse identical (entity, predicate, value) claims with no row context.

    Twins minted from two windows/spans of one extraction (claims
    2753/2758: same document, predicate and value, opposite verdicts)
    survive :func:`dedupe_claims` because their spans differ and neither
    carries row context. One fact must be one claim: identical
    ``(entity_id, predicate, normalised value)`` claims WITHOUT row
    context collapse to the highest-confidence copy (first wins ties),
    order preserved. Claims carrying distinct row context are never
    collapsed here — identical values in different rows are different
    facts, and :func:`dedupe_claims` already keys those by location.
    Returns ``(claims, dropped_count)``.
    """
    kept: list[Any] = []
    by_fact: dict[tuple[Any, ...], int] = {}
    dropped = 0
    for claim in claims:
        if _row_context(getattr(claim, "qualifier", None)) is not None:
            kept.append(claim)
            continue
        key = (
            getattr(claim, "entity_id", None),
            str(getattr(claim, "predicate", "")),
            _normalised_value(getattr(claim, "value", None)),
        )
        incumbent_at = by_fact.get(key)
        if incumbent_at is None:
            by_fact[key] = len(kept)
            kept.append(claim)
            continue
        dropped += 1
        if float(getattr(claim, "confidence", 0.0)) > float(
            getattr(kept[incumbent_at], "confidence", 0.0)
        ):
            kept[incumbent_at] = claim
    return kept, dropped


def known_claim_keys(records: Iterable[Mapping[str, Any]]) -> tuple[set, set]:
    """Span/context keys from a prior run's stored ``claims_key`` records."""
    spans: set = set()
    contexts: set = set()
    for record in records or ():
        span = record.get("span_key")
        if span:
            spans.add(tuple(span))
        context = record.get("context_key")
        if context:
            contexts.add(tuple(context))
    return spans, contexts


def filter_known_claims(
    claims: Sequence[Any], known: tuple[set, set], *, similarity: float = 1.0
) -> tuple[list[Any], int]:
    """Drop claims a prior run already stored (resume must not double-emit).

    A retried window overlaps its completed neighbours, so the model may return
    the same fact again. Facts already recorded under a completed window's
    extraction are excluded here instead of being written a second time. With
    ``similarity`` below 1.0 a claim is also dropped when a stored claim shares
    its predicate and location and carries a sufficiently similar value.
    """
    threshold = _checked_similarity(similarity)
    spans, contexts = known
    prior = _prior_locations(contexts) if threshold < 1.0 else {}
    kept: list[Any] = []
    dropped = 0
    for claim in claims:
        span_key, context_key = claim_dedupe_keys(claim)
        duplicate = span_key in spans or (context_key is not None and context_key in contexts)
        if not duplicate and threshold < 1.0:
            location = _claim_location(claim)
            if location is not None:
                value = _claim_value_text(claim)
                duplicate = any(
                    _value_similarity(value, prior_value) >= threshold
                    for prior_value in prior.get(location, ())
                )
        if duplicate:
            dropped += 1
            continue
        kept.append(claim)
    return kept, dropped


__all__ = [
    "CHUNK_BUDGET_EXHAUSTED",
    "CHUNK_FAILED_PREFIX",
    "CONTEXT_EXCEEDED",
    "DEFAULT_DEDUPE_SIMILARITY",
    "WINDOW_STRATEGIES",
    "ChunkResume",
    "ChunkedExtractError",
    "ChunkingConfig",
    "ContextExceeded",
    "OVERFLOW_SIGNATURES",
    "TextWindow",
    "WindowPlan",
    "claim_dedupe_keys",
    "claim_keys_record",
    "chunk_failed_code",
    "classify_failure",
    "dedupe_claims",
    "estimate_input_tokens",
    "filter_known_claims",
    "is_context_overflow",
    "known_claim_keys",
    "merge_ranges",
    "plan_windows",
    "shift_outcome",
    "split_window",
    "table_spans",
    "to_absolute_offsets",
    "uncovered_ranges",
]
