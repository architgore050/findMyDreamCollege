"""W4 context chunking: window planning, dedupe, failure codes, offset shifting.

Every case is offline and deterministic — no model, no network, no clock. The
planning tests use small budgets (a few hundred characters) so the window
arithmetic is readable; the sizing rule itself is proven by
``test_chunking_config_sizing_rule`` against the production numbers.
"""

from __future__ import annotations

import math

import pytest

from fmd.acquire.types import PageSpan
from fmd.db.repositories import ClaimCreate
from fmd.extract.chunking import (
    CONTEXT_EXCEEDED,
    ChunkedExtractError,
    ChunkingConfig,
    ContextExceeded,
    TextWindow,
    chunk_failed_code,
    claim_dedupe_keys,
    classify_failure,
    dedupe_claims,
    estimate_input_tokens,
    filter_known_claims,
    is_context_overflow,
    known_claim_keys,
    merge_ranges,
    plan_windows,
    split_window,
    to_absolute_offsets,
    uncovered_ranges,
)
from fmd.extract.tokens import TokenizerUnavailable, resolve_token_counter
from fmd.llm.providers import ProviderError

#: The measured llama.cpp answer that used to be recorded as ``http_error``.
MEASURED_OVERFLOW = "request (195492 tokens) exceeds the available context size (65536)"

PLAN_PARAMS = {"window_chars": 900, "overlap_chars": 80, "max_windows": 24, "min_window_chars": 200}


def _report(pages: int = 40) -> str:
    return "".join(
        f"Annual report page {number}: audit lines with numbers {number}00.\n\n"
        for number in range(1, pages + 1)
    )


def _page_map(text: str) -> list[PageSpan]:
    """The real page geometry of ``_report`` output: one page per blank-line block."""
    spans: list[PageSpan] = []
    start = 0
    page = 1
    while start < len(text):
        end = text.find("\n\n", start)
        end = len(text) if end == -1 else end + 2
        spans.append(PageSpan(page=page, char_start=start, char_end=end))
        start = end
        page += 1
    return spans


def _claim(
    predicate: str = "placement.eligible_count",
    *,
    char_start: int = 0,
    char_end: int = 5,
    value: object = 120,
    qualifier: dict | None = None,
    confidence: float = 0.9,
    extraction_id: int = 0,
) -> ClaimCreate:
    return ClaimCreate(
        extraction_id=extraction_id,
        entity_id=1,
        predicate=predicate,
        value=value,
        unit="count",
        qualifier=qualifier,
        quote=f"quote-{char_start}",
        char_start=char_start,
        char_end=char_end,
        confidence=confidence,
        method="extracted",
    )


# --------------------------------------------------------------------------- planning


def test_window_plan_covers_every_character_and_cuts_on_boundaries() -> None:
    text = _report()
    plan = plan_windows(text, **PLAN_PARAMS)

    assert plan.total_chars == len(text)
    assert plan.pages_total == 0  # no page map supplied
    # Cores tile the text exactly: every character is owned by one window,
    # overlap only duplicates, never gaps.
    assert sum(w.core_end - w.core_start for w in plan.windows) == len(text)
    previous_core = 0
    for window in plan.windows:
        assert text[window.char_start : window.char_end] == window.text
        assert window.core_start == previous_core
        previous_core = window.core_end
        # A cut never lands mid-line: the window body ends at a page or line
        # boundary (or at the raw budget cut when no boundary exists nearby).
        if window.char_end < len(text):
            assert (
                text[window.char_end - 2 : window.char_end] == "\n\n"
                or text[window.char_end - 1] == "\n"
            )
    assert previous_core == len(text)


def test_window_plan_overlaps_consecutive_windows() -> None:
    text = _report()
    plan = plan_windows(text, **PLAN_PARAMS)

    assert plan.window_count >= 2
    for first, second in zip(plan.windows[:-1], plan.windows[1:], strict=True):
        # The second window starts before the first one ends: the boundary text
        # is duplicated, so a quote straddling the cut is whole in one of them.
        assert second.char_start < first.char_end
        assert first.char_end - second.char_start >= 1
        # and never beyond the clamp (half a window)
        assert first.char_end - second.char_start <= PLAN_PARAMS["window_chars"] // 2
        assert text[second.char_start : first.char_end] in text[first.char_start : first.char_end]


def test_window_plan_cap_stops_and_reports_uncovered_pages() -> None:
    text = _report(pages=80)
    page_map = _page_map(text)
    plan = plan_windows(
        text,
        window_chars=900,
        overlap_chars=80,
        max_windows=3,
        min_window_chars=200,
        page_map=page_map,
    )

    assert plan.window_count == 3
    assert plan.truncated is True
    assert plan.pages_covered < plan.pages_total
    assert plan.pages_covered >= 3  # the cores still cover real pages
    assert plan.pages_total == 80


def test_window_plan_merges_a_small_tail_instead_of_a_stub_window() -> None:
    text = _report(pages=6)  # ~540 chars: barely two windows at these params
    plan = plan_windows(
        text, window_chars=300, overlap_chars=40, max_windows=24, min_window_chars=200
    )

    # The tail after the first cut is smaller than min_window_chars, so the
    # last window swallows it: the plan ends on the document end, not a stub.
    assert plan.windows[-1].char_end == len(text)
    assert all(w.length >= 200 for w in plan.windows) or plan.window_count == 1


def test_window_plan_single_window_when_text_fits() -> None:
    text = _report(pages=3)
    plan = plan_windows(text, **PLAN_PARAMS)

    assert plan.window_count == 1
    assert plan.truncated is False
    assert plan.windows[0].char_start == 0
    assert plan.windows[0].char_end == len(text)


def test_window_plan_pages_use_the_page_map() -> None:
    text = _report(pages=20)
    page_map = _page_map(text)
    plan = plan_windows(
        text,
        window_chars=950,
        overlap_chars=95,
        max_windows=24,
        min_window_chars=200,
        page_map=page_map,
    )

    first = plan.windows[0]
    assert first.core_pages[0] == 1
    assert plan.pages_total == 20
    # Window cores cover consecutive page runs without double-counting: the
    # sum of per-window core pages equals the pages actually covered.
    assert sum(len(w.core_pages) for w in plan.windows) == plan.pages_covered
    covered: set[int] = set()
    for window in plan.windows:
        assert not (covered & set(window.core_pages))
        covered.update(window.core_pages)
    assert covered == set(range(1, 21))


# --------------------------------------------------------------------------- sizing


def test_chunking_config_sizing_rule(monkeypatch) -> None:
    monkeypatch.delenv("FMD_MAX_MODEL_LEN", raising=False)

    class Profile:
        context_tokens = 65536
        max_tokens = 4096

    class Models:
        chunking = {
            "enabled": True,
            "chars_per_token": 4.0,
            "prompt_headroom_tokens": 2048,
            "overlap_tokens": 1024,
        }
        profiles = {"bulk_extract": Profile()}

    config = ChunkingConfig.from_models(Models(), Profile())
    # usable = context 65536 - output 4096 - headroom 2048 = 59392 tokens;
    # window_chars = 59392 * 4 chars/token; overlap = 1024 * 4 chars (~1 page).
    assert config.usable_tokens == 59392
    assert config.window_chars == 237568
    assert config.overlap_chars == 4096
    assert config.fits("x" * 237568)
    assert not config.fits("x" * 237569)


def test_chunking_config_prefers_the_chunking_block_over_the_profile() -> None:
    class Profile:
        context_tokens = 65536
        max_tokens = 4096

    class Models:
        chunking = {"context_tokens": 32000, "output_tokens": 1024, "enabled": False}
        profiles = {"bulk_extract": Profile()}

    config = ChunkingConfig.from_models(Models(), Profile())
    assert config.context_tokens == 32000
    assert config.output_tokens == 1024
    assert config.enabled is False
    assert config.usable_tokens == 32000 - 1024 - 2048


def test_chunking_config_defaults_without_the_block(monkeypatch) -> None:
    monkeypatch.delenv("FMD_MAX_MODEL_LEN", raising=False)
    config = ChunkingConfig.from_models(object(), None)
    assert config.context_tokens == 65536
    assert config.output_tokens == 4096
    assert config.enabled is True


def test_estimate_input_tokens_is_conservative() -> None:
    assert estimate_input_tokens("a" * 4000, "b" * 400, chars_per_token=4.0) == 1100
    assert estimate_input_tokens("", chars_per_token=4.0) == 0


# --------------------------------------------------------------------------- failure codes


def test_overflow_signature_matches_the_measured_error() -> None:
    assert is_context_overflow(MEASURED_OVERFLOW)
    assert is_context_overflow("This model's maximum context length is 65536 tokens")
    assert is_context_overflow("prompt is too long: 70000 tokens > 65536 maximum")
    assert not is_context_overflow("connection reset by peer")
    assert not is_context_overflow(None)


def test_classify_failure_maps_overflow_to_context_exceeded() -> None:
    overflow = ProviderError("http_error", MEASURED_OVERFLOW)
    assert classify_failure(overflow) == CONTEXT_EXCEEDED
    timeout = ProviderError("timeout", "local: request timed out")
    assert classify_failure(timeout) == "timeout"
    assert classify_failure(ValueError("boom")) == "ValueError"
    assert classify_failure(ContextExceeded("over budget")) == CONTEXT_EXCEEDED


def test_chunk_failed_code_is_the_stable_per_window_shape() -> None:
    assert chunk_failed_code(3) == "chunk_failed:3"
    failed = ChunkedExtractError(2, "all 2 window(s) failed")
    assert failed.reason == "chunk_failed:2"


# --------------------------------------------------------------------------- dedupe


def test_dedupe_merges_the_same_span_from_overlapping_windows() -> None:
    first = _claim(char_start=100, char_end=105, confidence=0.9)
    second = _claim(char_start=100, char_end=105, confidence=0.8)
    kept, dropped = dedupe_claims([first, second])

    assert dropped == 1
    assert len(kept) == 1
    assert kept[0].confidence == 0.9  # the stronger copy wins


def test_dedupe_merges_same_value_in_the_same_row_with_different_spans() -> None:
    row = {"table_index": 2, "row_index": 5, "row_label": "Eligible students"}
    first = _claim(char_start=100, char_end=110, value=120, qualifier={"row": row})
    second = _claim(char_start=400, char_end=415, value=120, qualifier={"row": row})
    # Same fact recovered a third time, back at the second span: the dropped
    # duplicate's span was never registered, the row context still merges it.
    third = _claim(char_start=400, char_end=415, value=120, qualifier={"row": row})

    kept, dropped = dedupe_claims([first, second, third])
    assert dropped == 2
    assert len(kept) == 1
    assert kept[0].char_start == 100


def test_dedupe_keeps_distinct_rows_and_predicates() -> None:
    first = _claim(
        char_start=100,
        char_end=110,
        value=120,
        qualifier={"row": {"table_index": 1, "row_index": 1}},
    )
    second = _claim(
        char_start=400,
        char_end=410,
        value=120,
        qualifier={"row": {"table_index": 1, "row_index": 2}},
    )
    other = _claim(
        predicate="placement.placed_count",
        char_start=100,
        char_end=110,
        value=120,
        qualifier={"row": {"table_index": 1, "row_index": 1}},
    )

    kept, dropped = dedupe_claims([first, second, other])
    assert dropped == 0
    assert len(kept) == 3
    # context-less claims never merge on value alone: no row context, no merge
    anonymous_a = _claim(char_start=10, char_end=20, value=120)
    anonymous_b = _claim(char_start=900, char_end=910, value=120)
    kept_two, dropped_two = dedupe_claims([anonymous_a, anonymous_b])
    assert dropped_two == 0
    assert len(kept_two) == 2


def test_dedupe_uses_the_context_quote_when_no_row_is_known() -> None:
    # canonicalise collapses runs of whitespace, so the two contexts compare equal
    first = _claim(
        char_start=10, char_end=20, value=120, qualifier={"context_quote": "eligible students"}
    )
    second = _claim(
        char_start=910, char_end=925, value=120, qualifier={"context_quote": "eligible  students"}
    )

    kept, dropped = dedupe_claims([first, second])
    assert dropped == 1
    assert len(kept) == 1


def test_dedupe_keys_shape() -> None:
    claim = _claim(qualifier={"row": {"table_index": 1, "row_index": 2}})
    span_key, context_key = claim_dedupe_keys(claim)
    assert span_key == ("placement.eligible_count", 0, 5)
    assert context_key == ("placement.eligible_count", "120", "row", "1", "2")


# --------------------------------------------------------------------------- resume


def test_filter_known_claims_drops_what_a_prior_run_stored() -> None:
    prior = [_claim(char_start=100, char_end=110, value=120)]
    known = known_claim_keys(
        [{"span_key": list(claim_dedupe_keys(prior[0])[0]), "context_key": None}]
    )
    retried_overlap = _claim(char_start=100, char_end=110, value=120)
    fresh = _claim(char_start=800, char_end=810, value=96)

    kept, dropped = filter_known_claims([retried_overlap, fresh], known)
    assert dropped == 1
    assert [c.char_start for c in kept] == [800]


# --------------------------------------------------------------------------- offsets


def test_to_absolute_offsets_shifts_spans_and_qualifier_spans() -> None:
    claim = _claim(
        char_start=10,
        char_end=20,
        qualifier={
            "context_char_start": 5,
            "context_char_end": 9,
            "row_char_start": 2,
            "row_char_end": 25,
            "row": {"table_index": 1, "row_index": 0},
        },
    )
    absolute = to_absolute_offsets(claim, 4000)

    assert absolute.char_start == 4010
    assert absolute.char_end == 4020
    assert absolute.qualifier["context_char_start"] == 4005
    assert absolute.qualifier["context_char_end"] == 4009
    assert absolute.qualifier["row_char_start"] == 4002
    assert absolute.qualifier["row_char_end"] == 4025
    assert absolute.qualifier["row"] == {"table_index": 1, "row_index": 0}
    # the original claim is untouched (append-only evidence discipline)
    assert claim.char_start == 10


def test_to_absolute_offsets_is_identity_at_window_one() -> None:
    claim = _claim(char_start=10, char_end=20)
    assert to_absolute_offsets(claim, 0) is claim


# ----------------------------------------------------------------- W8 headings


def test_plan_windows_prefers_cutting_at_a_heading_boundary() -> None:
    # The heading sits inside the cut's look-back zone (target 400, zone 60),
    # so the window ends exactly where the section begins and the section
    # opens the next window: its breadcrumb governs that whole window.
    text = (
        "Chapter intro lines that fill space before the first heading.\n"
        + ("Body line with numbers 12345.\n" * 10)
        + "4. Fees\n"
        + ("Fee table line with numbers 67890.\n" * 30)
    )
    heading_start = text.index("4. Fees")
    assert 340 <= heading_start <= 400  # inside the first cut's look-back zone
    plan = plan_windows(
        text,
        window_chars=400,
        overlap_chars=60,
        max_windows=8,
        min_window_chars=50,
        section_starts=(heading_start,),
    )

    assert plan.window_count >= 2
    first = plan.windows[0]
    assert first.char_end == heading_start
    # Window 2 starts back inside the overlap zone (straddle safety) but its
    # owned core begins exactly at the heading.
    second = plan.windows[1]
    assert second.core_start == heading_start
    assert text[second.core_start :][: len("4. Fees")] == "4. Fees"


def test_plan_windows_without_headings_is_unchanged() -> None:
    text = _report(pages=6)
    baseline = plan_windows(text, **PLAN_PARAMS)
    with_starts = plan_windows(text, section_starts=(), **PLAN_PARAMS)
    assert [w.char_start for w in baseline.windows] == [w.char_start for w in with_starts.windows]
    assert [w.char_end for w in baseline.windows] == [w.char_end for w in with_starts.windows]


def test_plan_windows_split_inside_an_oversized_section() -> None:
    # One section far larger than the budget: no heading falls inside the
    # look-back zone, so the plan falls back to page/line cuts inside it.
    text = "4. Fees\n" + ("Fee table row with numbers 12345.\n\n" * 120)
    plan = plan_windows(
        text,
        window_chars=500,
        overlap_chars=80,
        max_windows=24,
        min_window_chars=100,
        section_starts=(0,),
    )
    assert plan.window_count >= 2
    assert plan.windows[0].text.startswith("4. Fees")
    # Every window covering the section body is inside the same section.
    assert all(window.char_end <= len(text) for window in plan.windows)


# ------------------------------------------------------- structural windowing


def _structured_report() -> tuple[str, list[int], list[tuple[int, int]]]:
    """Sections with a caption+header+rows table between Fees and Placement."""
    parts: list[str] = []
    sections: list[int] = []
    cursor = 0

    def add(body: str, *, heading: bool = False) -> None:
        nonlocal cursor
        if heading:
            sections.append(cursor)
        parts.append(body)
        cursor += len(body)

    add("1. Introduction\n" + ("Intro line with words and numbers 42.\n" * 12), heading=True)
    add("2. Fees\n", heading=True)
    table_start = cursor
    add(
        "Table 4: Fee structure\n"
        "Particulars | Amount\n"
        "Tuition fee | 120000\n"
        "Hostel fee | 80000\n"
        "Total | 200000\n"
    )
    table_end = cursor
    add("3. Placement\n" + ("Placement line with numbers 96.\n" * 12), heading=True)
    return "".join(parts), sections, [(table_start, table_end)]


STRUCTURAL_PARAMS = {
    "window_chars": 300,
    "overlap_chars": 40,
    "max_windows": 24,
    "min_window_chars": 50,
}


def test_structural_windows_never_split_a_table_from_its_header() -> None:
    text, sections, tables = _structured_report()
    table_start, table_end = tables[0]
    plan = plan_windows(
        text,
        section_starts=sections,
        protected_spans=tables,
        strategy="structural",
        max_window_chars=600,
        **STRUCTURAL_PARAMS,
    )

    assert plan.strategy == "structural"
    assert plan.protected_spans == 1
    assert plan.split_structures == 0
    # No cut lands strictly inside the table: caption, header and every row
    # stay in one window because the whole block fits the guard.
    for window in plan.windows:
        assert not (table_start < window.char_end < table_end)
    holder = next(w for w in plan.windows if w.char_start <= table_start < w.char_end)
    assert holder.char_end >= table_end


def test_structural_windows_align_to_section_starts() -> None:
    text, sections, _tables = _structured_report()
    guard = 300
    plan = plan_windows(text, section_starts=sections, strategy="structural", **STRUCTURAL_PARAMS)

    starts = sorted(set(sections))
    bounds = [*starts, len(text)]
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        if end - start > guard:
            continue  # an oversized section is allowed to split inside
        # A section that fits the guard is never cut through.
        assert not any(start < w.char_end < end for w in plan.windows), (start, end)
    # Overlap (if any) stays inside one section: no section starts inside a
    # duplicated region.
    for first, second in zip(plan.windows[:-1], plan.windows[1:], strict=True):
        if second.char_start < first.char_end:
            assert not any(second.char_start < s < first.char_end for s in starts)
    # Cores still tile the text exactly.
    assert sum(w.core_end - w.core_start for w in plan.windows) == len(text)


def test_structural_max_window_guard_splits_an_oversized_table_visibly() -> None:
    text, sections, tables = _structured_report()
    guard = 60
    plan = plan_windows(
        text,
        section_starts=sections,
        protected_spans=tables,
        strategy="structural",
        max_window_chars=guard,
        window_chars=600,
        overlap_chars=10,
        max_windows=48,
        min_window_chars=10,
    )

    # The guard is hard: every window body (overlap included) fits it.
    assert all(window.length <= guard for window in plan.windows)
    # The table could not stay whole at this guard: the split is recorded, and
    # the plan still covers the document without gaps.
    assert plan.split_structures >= 1
    assert sum(w.core_end - w.core_start for w in plan.windows) == len(text)
    for window in plan.windows:
        assert text[window.char_start : window.char_end] == window.text


def test_fixed_strategy_is_the_default_and_unchanged() -> None:
    text = _report()
    default = plan_windows(text, **PLAN_PARAMS)
    fixed = plan_windows(text, strategy="fixed", protected_spans=((0, 300),), **PLAN_PARAMS)

    assert default.strategy == fixed.strategy == "fixed"
    assert [(w.char_start, w.char_end) for w in default.windows] == [
        (w.char_start, w.char_end) for w in fixed.windows
    ]


def test_unknown_window_strategy_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError, match="unknown window strategy"):
        plan_windows("body\n", strategy="clever", **PLAN_PARAMS)


def test_chunking_config_reads_window_strategy_and_dedupe_similarity() -> None:
    class Models:
        chunking = {
            "window": {"strategy": "structural"},
            "dedupe": {"similarity": 0.8},
        }

    config = ChunkingConfig.from_models(Models(), None)
    assert config.window_strategy == "structural"
    assert config.dedupe_similarity == 0.8

    class Flat:
        chunking = {"window_strategy": "structural", "dedupe_similarity": 0.7}

    assert ChunkingConfig.from_models(Flat(), None).dedupe_similarity == 0.7

    class Extract:
        extract = {"window": {"strategy": "structural", "max_window_chars": 1234}}
        chunking = {"window": {"strategy": "fixed"}}

    config = ChunkingConfig.from_models(Extract(), None)
    assert config.window_strategy == "structural"  # literal extract.window wins
    assert config.guarded_window_chars == min(config.window_chars, 1234)

    import pytest

    with pytest.raises(ValueError, match="dedupe.similarity"):
        ChunkingConfig(dedupe_similarity=1.5)
    with pytest.raises(ValueError, match="window.strategy"):
        ChunkingConfig(window_strategy="clever")


def test_table_spans_locates_caption_header_and_rows() -> None:
    from fmd.acquire.types import Table
    from fmd.extract.chunking import table_spans

    text = (
        "Intro paragraph before the table.\n"
        "Table 4: Fee structure\n"
        "Particulars | Amount\n"
        "Tuition fee | 120000\n"
        "Hostel fee | 80000\n"
        "Closing paragraph after the table.\n"
    )
    table = Table(
        rows=[["Particulars", "Amount"], ["Tuition fee", "120000"], ["Hostel fee", "80000"]],
        page=1,
        caption="Table 4: Fee structure",
    )
    spans = table_spans(text, [table], [PageSpan(page=1, char_start=0, char_end=len(text))])

    assert len(spans) == 1
    start, end = spans[0]
    assert start == text.index("Table 4: Fee structure")
    assert text[start:end].rstrip().endswith("Hostel fee | 80000")
    assert "Closing paragraph" not in text[start:end]


def test_table_spans_falls_back_to_the_page_when_cells_do_not_match() -> None:
    from fmd.acquire.types import Table
    from fmd.extract.chunking import table_spans

    text = "one\ntwo\nthree\n"
    table = Table(rows=[["unseen cell", "99"]], page=1)
    spans = table_spans(text, [table], [PageSpan(page=1, char_start=0, char_end=len(text))])

    assert spans == ((0, len(text)),)  # whole-line page span, never guessed cells


# ------------------------------------------------------- dedupe similarity


def test_dedupe_similarity_merges_near_duplicate_values_in_the_same_row() -> None:
    row = {"table_index": 1, "row_index": 2}
    first = _claim(char_start=100, char_end=110, value="120 students", qualifier={"row": row})
    second = _claim(char_start=400, char_end=415, value="120 student", qualifier={"row": row})

    exact, dropped_exact = dedupe_claims([first, second])
    assert dropped_exact == 0 and len(exact) == 2

    fuzzy, dropped_fuzzy = dedupe_claims([first, second], similarity=0.95)
    assert dropped_fuzzy == 1
    assert len(fuzzy) == 1
    # Dedupe only drops; the kept claim keeps its own verbatim quote and span.
    assert fuzzy[0].quote == first.quote
    assert (fuzzy[0].char_start, fuzzy[0].char_end) == (100, 110)


def test_dedupe_similarity_never_merges_across_rows_or_without_a_location() -> None:
    first = _claim(
        char_start=100,
        char_end=110,
        value="120 students",
        qualifier={"row": {"table_index": 1, "row_index": 1}},
    )
    other_row = _claim(
        char_start=400,
        char_end=415,
        value="120 students",
        qualifier={"row": {"table_index": 1, "row_index": 2}},
    )
    anonymous = _claim(char_start=900, char_end=910, value="120 students")
    anonymous_two = _claim(char_start=990, char_end=1005, value="120 student")

    kept, dropped = dedupe_claims([first, other_row, anonymous, anonymous_two], similarity=0.95)
    assert dropped == 0
    assert len(kept) == 4


def test_dedupe_similarity_keeps_distant_values_apart() -> None:
    row = {"table_index": 1, "row_index": 3}
    first = _claim(char_start=100, char_end=110, value=120, qualifier={"row": row})
    second = _claim(char_start=400, char_end=415, value=129, qualifier={"row": row})

    kept, dropped = dedupe_claims([first, second], similarity=0.9)
    assert dropped == 0 and len(kept) == 2


def test_filter_known_claims_similarity_matches_prior_values_in_the_same_row() -> None:
    row = {"table_index": 1, "row_index": 2}
    prior = _claim(char_start=100, char_end=110, value="120 students", qualifier={"row": row})
    _span, context = claim_dedupe_keys(prior)
    known = known_claim_keys([{"span_key": [1, 2, 3], "context_key": list(context)}])
    retried = _claim(char_start=700, char_end=720, value="120 student", qualifier={"row": row})

    kept_exact, dropped_exact = filter_known_claims([retried], known)
    assert dropped_exact == 0 and len(kept_exact) == 1

    kept, dropped = filter_known_claims([retried], known, similarity=0.95)
    assert dropped == 1 and kept == []


def test_dedupe_similarity_never_relaxes_span_publication() -> None:
    from datetime import UTC, datetime

    from fmd.extract.schemas import ExtractedField, PlacementReport
    from fmd.extract.validate import validate_document

    text = "Eligible students: 120\nStudents placed: 96\n"
    observed = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)
    exact = validate_document(
        PlacementReport(eligible_count=ExtractedField(quote="Eligible students: 120")),
        text,
        extraction_id=0,
        entity_id=1,
        observed_at=observed,
    )
    assert len(exact.claims) == 1
    claim = exact.claims[0]
    assert text[claim.char_start : claim.char_end] == claim.quote

    # A near-duplicate quote that is not verbatim in the source is still
    # rejected/abstained by validation; dedupe similarity cannot publish it.
    # (Audit-fix W2-B restored the brief's >=0.95 fuzzy rung: a near-miss at
    # or above threshold publishes the DOCUMENT substring — here 120, never
    # the model's 121 — while a farther near-miss still rejects below.)
    near = validate_document(
        PlacementReport(eligible_count=ExtractedField(quote="Eligible students: 121")),
        text,
        extraction_id=0,
        entity_id=1,
        observed_at=observed,
    )
    assert [item.value for item in near.claims] == [120]
    assert near.claims[0].quote == "Eligible students: 120"
    assert text[near.claims[0].char_start : near.claims[0].char_end] == near.claims[0].quote

    wrong = validate_document(
        PlacementReport(eligible_count=ExtractedField(quote="Eligible students: 999")),
        text,
        extraction_id=0,
        entity_id=1,
        observed_at=observed,
    )
    assert wrong.claims == []
    assert all(outcome.outcome != "resolved" for outcome in wrong.outcomes)

    # And the dedupe threshold never rewrites a kept claim's span or quote.
    for threshold in (1.0, 0.95, 0.5):
        kept, _dropped = dedupe_claims([claim], similarity=threshold)
        assert kept[0].quote == claim.quote
        assert (kept[0].char_start, kept[0].char_end) == (claim.char_start, claim.char_end)


# --------------------------------------------------------------------------- token sizing
# The served tokenizer measures median 3.175 chars/token (p10 2.0); the old
# 4.0 assumption over-filled windows and the first window of most chunked
# documents overflowed. These cases pin the token-accurate path.


class _CharCounter:
    """Deterministic fake tokenizer: one token per ``chars_per_token`` chars."""

    def __init__(self, chars_per_token: float = 2.0, source: str = "measured") -> None:
        self.chars_per_token = chars_per_token
        self.source = source
        self.detail = "fake"

    def count(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token) if text else 0


def test_token_budget_bounds_every_window_and_keeps_full_coverage() -> None:
    text = _report(pages=40)
    counter = _CharCounter(2.0)
    plan = plan_windows(
        text,
        window_chars=10_000,  # deliberately larger than the token budget allows
        overlap_chars=200,
        max_windows=100,
        min_window_chars=100,
        token_budget=300,
        token_counter=counter,
    )

    assert plan.token_budget == 300
    assert plan.token_source == "measured"
    assert plan.max_window_tokens <= 300
    assert all(window.tokens is not None and window.tokens <= 300 for window in plan.windows)
    # Shrinking never drops text: the cores still tile the document exactly.
    assert sum(w.core_end - w.core_start for w in plan.windows) == len(text)
    assert plan.truncated is False


def test_token_budget_is_a_hard_guard_with_large_overlap() -> None:
    text = "x" * 5000
    counter = _CharCounter(2.0)
    plan = plan_windows(
        text,
        window_chars=5000,
        overlap_chars=1000,
        max_windows=20,
        min_window_chars=10,
        token_budget=250,
        token_counter=counter,
    )

    assert plan.window_count >= 2
    for window in plan.windows:
        assert counter.count(window.text) <= 250, (window.index, window.length)


def test_token_budget_boundary_is_inclusive() -> None:
    counter = _CharCounter(2.0)
    exact = plan_windows(
        "x" * 200,
        window_chars=500,
        overlap_chars=0,
        max_windows=1,
        token_budget=100,
        token_counter=counter,
    )
    assert exact.windows[0].tokens == 100  # exactly at the budget still fits

    over = plan_windows(
        "x" * 201,
        window_chars=500,
        overlap_chars=0,
        max_windows=2,
        token_budget=100,
        token_counter=counter,
    )
    assert all(window.tokens <= 100 for window in over.windows)
    # Nothing is dropped: the oversized body is cut, and the tail continues.
    assert over.windows[-1].core_end == 201
    assert sum(window.core_end - window.core_start for window in over.windows) == 201


def test_conservative_fallback_defaults_to_two_chars_per_token(monkeypatch) -> None:
    monkeypatch.delenv("FMD_MAX_MODEL_LEN", raising=False)
    config = ChunkingConfig.from_models(object(), None)

    assert config.chars_per_token == 2.0
    assert config.window_chars == config.usable_tokens * 2
    counter = resolve_token_counter("auto")
    assert counter.source == "estimated"
    assert counter.count("a" * 400) == 200


def test_measured_policy_without_tokenizer_fails_loudly() -> None:
    with pytest.raises(TokenizerUnavailable):
        ChunkingConfig(tokenizer="measured").token_counter()


def test_estimated_policy_honours_the_configured_ratio() -> None:
    counter = resolve_token_counter("estimated", chars_per_token=3.0)
    assert counter.source == "estimated"
    assert counter.count("a" * 10) == 4  # ceil(10 / 3)


def test_window_chars_for_uses_the_measured_document_ratio() -> None:
    config = ChunkingConfig(context_tokens=1000, output_tokens=100, prompt_headroom_tokens=100)
    counter = _CharCounter(3.0)
    # usable = 800 tokens; 3000 chars measure 1000 tokens -> 3.0 chars/token.
    assert config.window_chars_for("x" * 3000, counter) == 2400
    # The estimated counter falls back to the configured ratio.
    estimated = _CharCounter(2.0, source="estimated")
    assert config.window_chars_for("x" * 3000, estimated) == 1600


def test_chunking_context_prefers_the_served_max_model_len(monkeypatch) -> None:
    monkeypatch.setenv("FMD_MAX_MODEL_LEN", "32768")
    config = ChunkingConfig.from_models(object(), None)
    assert config.context_tokens == 32768


def test_chunking_context_never_exceeds_the_served_max_model_len(monkeypatch) -> None:
    # A configured budget above the served -c would silently defeat the hard
    # token guard, so the served ceiling wins over both the block and the profile.
    monkeypatch.setenv("FMD_MAX_MODEL_LEN", "32768")

    class Profile:
        context_tokens = 65536
        max_tokens = 4096

    class Models:
        chunking = {"context_tokens": 65536}
        profiles = {"bulk_extract": Profile()}

    config = ChunkingConfig.from_models(Models(), Profile())
    assert config.context_tokens == 32768
    assert config.usable_tokens == 32768 - 4096 - 2048


def test_chunking_context_is_per_slot(monkeypatch) -> None:
    """llama.cpp's -c is shared by -np slots: budget one slot, not the total."""
    monkeypatch.setenv("FMD_MAX_MODEL_LEN", "65536")

    class Local:
        # config/models.yaml: max_concurrency = ${FMD_PARALLEL_SLOTS:-2} = -np.
        max_concurrency = 2

    class Models:
        providers = {"local": Local()}

    config = ChunkingConfig.from_models(Models(), None)
    assert config.context_tokens == 32768
    assert config.usable_tokens == 32768 - 4096 - 2048


def test_chunking_context_with_one_slot_is_the_served_total(monkeypatch) -> None:
    monkeypatch.setenv("FMD_MAX_MODEL_LEN", "32768")

    class Local:
        max_concurrency = 1

    class Models:
        providers = {"local": Local()}

    assert ChunkingConfig.from_models(Models(), None).context_tokens == 32768


def test_chunking_block_budget_is_not_slot_split_without_served_value(monkeypatch) -> None:
    """An explicit chunking budget is per-request already: only lower, never split."""
    monkeypatch.delenv("FMD_MAX_MODEL_LEN", raising=False)

    class Local:
        max_concurrency = 2

    class Models:
        providers = {"local": Local()}
        chunking = {"context_tokens": 800}

    class Profile:
        context_tokens = 65536
        max_tokens = 4096

    assert ChunkingConfig.from_models(Models(), Profile()).context_tokens == 800


def test_chunking_context_without_served_value_is_conservatively_per_slot(monkeypatch) -> None:
    """No served -c must not hand the whole declared ceiling to one request.

    The profile ceiling must fit the server's total, so splitting it by the
    slot count can never exceed what one slot serves. Assuming the whole
    ceiling is the bug that rejected documents as context_exceeded instead of
    chunking them (the server was serving -c 65536 over -np 2).
    """
    monkeypatch.delenv("FMD_MAX_MODEL_LEN", raising=False)

    class Local:
        max_concurrency = 2

    class Models:
        providers = {"local": Local()}

    class Profile:
        context_tokens = 65536
        max_tokens = 4096

    config = ChunkingConfig.from_models(Models(), Profile())
    assert config.context_tokens == 32768
    assert config.usable_tokens == 32768 - 4096 - 2048


def test_plan_raises_when_even_one_char_exceeds_the_budget() -> None:
    class HugeCounter:
        source = "measured"
        detail = "ten tokens per char"

        def count(self, text: str) -> int:
            return len(text) * 10

    with pytest.raises(ContextExceeded):
        plan_windows(
            "text that cannot fit",
            window_chars=1000,
            overlap_chars=0,
            max_windows=4,
            token_budget=1,
            token_counter=HugeCounter(),
        )


# --------------------------------------------------------------------------- recovery splitting


def test_split_window_partitions_the_core_at_a_paragraph_boundary() -> None:
    text = "first half line.\n\n" * 40 + "second half line.\n\n" * 40
    parent = plan_windows(text, window_chars=len(text), overlap_chars=0, max_windows=1).windows[0]

    pair = split_window(text, parent, first_index=2)

    assert pair is not None
    left, right = pair
    assert (left.index, right.index) == (2, 3)
    # Cores tile the parent exactly: no gap, no double-count.
    assert left.core_start == parent.core_start
    assert left.core_end == right.core_start
    assert right.core_end == parent.core_end
    # Both children are verbatim slices and the boundary is a paragraph edge.
    assert left.text == text[left.char_start : left.char_end]
    assert right.text == text[right.char_start : right.char_end]
    assert text[left.core_end - 2 : left.core_end] == "\n\n"


def test_split_window_cuts_near_the_midpoint_not_the_band_edge() -> None:
    # Dense paragraph boundaries: the last one in the search band is ~62% into
    # the parent, the nearest one is the midpoint. The split must pick the
    # nearest, or the larger child overflows again and burns a retry.
    text = "line of text.\n\n" * 400
    parent = plan_windows(text, window_chars=len(text), overlap_chars=0, max_windows=1).windows[0]

    pair = split_window(text, parent, first_index=2)

    assert pair is not None
    left, right = pair
    assert left.core_end == right.core_start
    assert text[left.core_end - 2 : left.core_end] == "\n\n"
    midpoint = (parent.core_start + parent.core_end) // 2
    assert abs(left.core_end - midpoint) <= (parent.core_end - parent.core_start) // 10


def test_split_window_refuses_a_one_char_window() -> None:
    window = TextWindow(index=1, char_start=0, char_end=1, core_start=0, core_end=1, text="x")
    assert split_window("x", window, first_index=2) is None


def test_split_window_counts_tokens_when_a_counter_is_given() -> None:
    text = "a" * 100 + "\n\n" + "b" * 100
    parent = plan_windows(text, window_chars=len(text), overlap_chars=0, max_windows=1).windows[0]
    pair = split_window(text, parent, first_index=2, token_counter=_CharCounter(2.0))
    assert pair is not None
    left, right = pair
    assert left.tokens == math.ceil(len(left.text) / 2)
    assert right.tokens == math.ceil(len(right.text) / 2)


# --------------------------------------------------------------------------- coverage honesty


def test_uncovered_ranges_reports_the_gaps() -> None:
    covered = merge_ranges([(5, 10), (0, 3), (8, 12)])
    assert covered == ((0, 3), (5, 12))
    assert uncovered_ranges(covered, 0, 15) == ((3, 5), (12, 15))
    assert uncovered_ranges(((0, 15),), 0, 15) == ()
