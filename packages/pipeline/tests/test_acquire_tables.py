from __future__ import annotations

from fmd.acquire.tables import associate_headers, is_numeric_cell, table_confidence


def _cell(
    row: int,
    col: int,
    text: str,
    *,
    row_span: int = 1,
    col_span: int = 1,
    header: bool = False,
) -> dict[str, object]:
    return {
        "start_row_offset_idx": row,
        "end_row_offset_idx": row + row_span,
        "start_col_offset_idx": col,
        "end_col_offset_idx": col + col_span,
        "row_span": row_span,
        "col_span": col_span,
        "text": text,
        "column_header": header,
    }


def test_numeric_detection_accepts_rupee_and_grouping() -> None:
    assert is_numeric_cell("₹50,000")
    assert is_numeric_cell("60")
    assert not is_numeric_cell("BSc MLT")
    assert not is_numeric_cell("")


def test_unambiguous_header_is_recorded_for_each_numeric_cell() -> None:
    cells = [
        _cell(0, 0, "Programme", header=True),
        _cell(0, 1, "Tuition fee", header=True),
        _cell(1, 0, "BSc MLT"),
        _cell(1, 1, "₹50,000"),
    ]

    association = associate_headers(cells)

    assert association.column_header_uncertain is False
    assert len(association.cells) == 1
    link = association.cells[0]
    assert (link.row, link.col, link.header_text) == (1, 1, "Tuition fee")
    assert link.ambiguous is False
    assert table_confidence(cells) == 1.0


def test_merged_header_marks_the_association_uncertain() -> None:
    # One header spans "Tuition" and "Hostel": a value under either column cannot
    # be attributed to a single header.
    cells = [
        _cell(0, 1, "Fees", col_span=2, header=True),
        _cell(1, 1, "50000"),
        _cell(1, 2, "20000"),
    ]

    association = associate_headers(cells)

    assert association.column_header_uncertain is True
    assert all(cell.ambiguous for cell in association.cells)
    assert all(cell.reason == "merged_header_span" for cell in association.cells)
    assert all(cell.header_text == "Fees" for cell in association.cells)
    assert table_confidence(cells) == 0.0


def test_missing_header_is_uncertain_not_guessed() -> None:
    cells = [_cell(0, 0, "60"), _cell(0, 1, "120")]

    association = associate_headers(cells)

    assert association.column_header_uncertain is True
    assert {cell.reason for cell in association.cells} == {"no_column_header"}
    assert all(cell.header_text is None for cell in association.cells)


def test_multiple_headers_above_a_value_are_ambiguous() -> None:
    # Two header cells overlap the same column (merged layout): neither can be
    # chosen as the single owner.
    cells = [
        _cell(0, 0, "Fee", col_span=2, header=True),
        _cell(0, 1, "Annual fee", header=True),
        _cell(1, 1, "50000"),
    ]

    association = associate_headers(cells)

    link = association.cells[0]
    assert link.ambiguous is True
    assert link.reason == "multiple_column_headers"
    assert link.header_text == "Annual fee | Fee"


def test_merged_numeric_cell_is_uncertain() -> None:
    cells = [
        _cell(0, 0, "Fee", header=True),
        _cell(1, 0, "50000", col_span=2),
    ]

    association = associate_headers(cells)

    assert association.cells[0].ambiguous is True
    assert association.cells[0].reason == "merged_numeric_cell"


def test_table_without_numbers_reports_no_confidence() -> None:
    cells = [_cell(0, 0, "Programme", header=True), _cell(1, 0, "BSc MLT")]
    assert table_confidence(cells) is None
    assert associate_headers(cells).column_header_uncertain is False


def test_large_table_association_is_linearish() -> None:
    # CR-53: a 10k-cell table must not pay the old O(n^2) rescan. 200 rows x
    # 50 cols with a flagged header row: every numeric cell resolves to its
    # column header, fast enough that a quadratic scan cannot pass.
    import time

    cols = 50
    rows = 200
    cells = [_cell(0, c, f"Col {c}", header=True) for c in range(cols)]
    for r in range(1, rows):
        for c in range(cols):
            cells.append(_cell(r, c, str(r * cols + c)))

    started = time.perf_counter()
    association = associate_headers(cells)
    elapsed = time.perf_counter() - started

    assert len(association.cells) == (rows - 1) * cols
    assert all(link.header_text == f"Col {link.col}" for link in association.cells)
    assert association.column_header_uncertain is False
    assert elapsed < 2.0, f"association took {elapsed:.2f}s for 10k cells (quadratic?)"


def test_outline_policy_bounds_heading_detection() -> None:
    # CR-51: the registry OutlinePolicy is the single heading-threshold
    # source for canonical sections — shrinking heading_max_chars refuses
    # a heading the default policy accepts.
    from fmd.acquire.canonical import OutlinePolicy, looks_like_heading

    heading = "FEE STRUCTURE AND HOSTEL CHARGES NOTICE"  # 38 chars, all caps
    assert looks_like_heading(heading)
    strict = OutlinePolicy(heading_max_chars=20)
    assert not looks_like_heading(heading, strict)
