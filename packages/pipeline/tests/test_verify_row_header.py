"""Interleaved-row context for the verifier (verify-phase1 Fix 3, offline).

False rejects 2812/2836/1857/1909: interleaved tables print a row's label
and its date/value in fragments >600 chars apart, and the verifier window
centred on the quote carried neither the row header nor the association.
The header row's span now widens the seed window (and travels in the
payload), and prompt v9 judges row-wise.
"""

from __future__ import annotations

import re
from typing import Any

from fmd.acquire.types import Table
from fmd.extract.validate import _all_rows, _compose_row_span, _header_span_for
from fmd.verify.policy import VerifyPolicy
from fmd.verify.prompts import load_prompt
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView
from fmd.verify.verifier import Verifier, bundle_claims, field_payload, seed_span

KEY_RE = re.compile(r'"key":\s*"([^"]+)"')
HEADER = "Course | Registration opens | Registration closes"
FILLER = ("Other programme fragments print here in interleaved order. " * 14)[:720]
VALUE = "18 October 2026"
TEXT = f"{HEADER}\n{FILLER}\n3. B.Sc. MLT | {VALUE}\n"


class RecordingRouter:
    def __init__(self, verdict: str = "supported") -> None:
        self.verdict = verdict
        self.calls: list[dict[str, Any]] = []

    def call(self, purpose, schema, system, user, input_ref):
        keys = KEY_RE.findall(user)
        self.calls.append({"user": user, "keys": keys})
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {"key": key, "verdict": self.verdict, "reason": "scripted"} for key in keys
                ]
            }
        )


def _interleaved_claim() -> ClaimView:
    value_start = TEXT.index(VALUE)
    label_start = TEXT.index("3. B.Sc. MLT")
    return ClaimView(
        key="k1",
        predicate="exam.registration_closes",
        quote=VALUE,
        char_start=value_start,
        char_end=value_start + len(VALUE),
        claim_id=1,
        value="2026-10-18",
        row_label="3. B.Sc. MLT",
        column_header="Registration closes",
        row_span=(label_start, value_start + len(VALUE)),
        header_span=(0, len(HEADER)),
    )


def test_header_span_located_for_table_row() -> None:
    text = "Particulars | Amount\nTuition fee | 120000\nHostel fee | 80000\n"
    table = Table(
        rows=[["Particulars", "Amount"], ["Tuition fee", "120000"], ["Hostel fee", "80000"]],
        page=1,
    )

    span = _header_span_for(text, [table], 0, 1)

    assert span is not None
    assert text[slice(*span)] == "Particulars | Amount"


def test_composed_row_resolution_carries_header_span() -> None:
    text = "Particulars | Amount\nTuition fee | 120000\nHostel fee | 80000\n"
    table = Table(
        rows=[["Particulars", "Amount"], ["Tuition fee", "120000"], ["Hostel fee", "80000"]],
        page=1,
    )

    resolution = _compose_row_span(text, "Tuition fee 120000", [table], _all_rows([table]), "x")

    assert resolution.status == "resolved"
    assert resolution.header_span is not None
    assert text[slice(*resolution.header_span)] == "Particulars | Amount"


def test_long_distance_header_widens_seed_window() -> None:
    """>600-char row-header distance: the window carries the header row."""
    claim = _interleaved_claim()
    assert claim.char_start - claim.header_span[1] > 600  # type: ignore[union-attr]

    start, end = seed_span(claim, chars=1200)
    assert start == 0  # header row included
    assert end >= claim.char_end

    bundles = bundle_claims([claim], TEXT, chars=1200, max_fields=8)
    assert HEADER in bundles[0].window
    assert VALUE in bundles[0].window


def test_header_and_row_spans_travel_in_payload() -> None:
    claim = _interleaved_claim()

    payload = field_payload(claim)

    assert payload["header_span"] == [0, len(HEADER)]
    assert payload["row_span"] == list(claim.row_span)  # type: ignore[arg-type]
    assert payload["row_label"] == "3. B.Sc. MLT"
    assert payload["column_header"] == "Registration closes"


def test_header_span_parsed_from_claim_qualifier() -> None:
    claim = ClaimView.from_claim(
        {
            "id": 7,
            "predicate": "exam.registration_closes",
            "quote": VALUE,
            "char_start": TEXT.index(VALUE),
            "char_end": TEXT.index(VALUE) + len(VALUE),
            "value": "2026-10-18",
            "qualifier": {
                "row_header_char_start": 0,
                "row_header_char_end": len(HEADER),
                "row": {"row_label": "3. B.Sc. MLT", "column_header": "Registration closes"},
            },
        },
        key="k1",
    )

    assert claim.header_span == (0, len(HEADER))


def test_interleaved_claim_verifies_with_header_in_window() -> None:
    claim = _interleaved_claim()
    router = RecordingRouter("supported")
    verifier = Verifier(
        router,
        policy=VerifyPolicy(window_chars=1200, bundle_fields=8, max_claims_per_run=500),
    )

    run = verifier.verify_claims([claim], text=TEXT)

    assert run.decisions[0].status == "supported"
    assert len(router.calls) == 1
    assert HEADER in router.calls[0]["user"]


def test_plain_claim_seed_unchanged_without_spans() -> None:
    claim = ClaimView(
        key="k1",
        predicate="seats.intake",
        quote="Intake 20",
        char_start=10,
        char_end=19,
        claim_id=1,
        value=20,
    )

    assert seed_span(claim, chars=1200) == (10, 19)


def test_prompt_v9_states_interleaved_row_rule_in_both_passes() -> None:
    for name in ("verify", "verify_repair"):
        prompt = load_prompt(name, "v9")
        flattened = " ".join(prompt.text.split()).lower()
        assert "interleaved" in flattened
        assert "row-wise" in flattened or "same table row" in flattened
    # v8 stays on disk (prompt changes keep old files).
    assert load_prompt("verify", "v8").version == "v8"
    assert load_prompt("verify_repair", "v8").version == "v8"
