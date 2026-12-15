"""Recognition-status reconciliation (pure): ranking, supersede choice, review.

The UGC inventory repeats an institution with different 2(f)/12(B)/Section-III
statuses. These tests pin the documented strength order and the shapes seen in
the drained corpus (one entity with 2(f) and 2(f) & 12B; one with Section-III &
12B, Section-III and 2(f)).
"""

from __future__ import annotations

from fmd.ingest.recognition import (
    RecognitionRow,
    decide_recognition,
    identity_conflict,
    recognition_components,
    recognition_rank,
)


def test_rank_follows_the_ugc_act_semantics() -> None:
    # 12(B) implies 2(f), so both spellings rank the same and above bare 2(f).
    assert recognition_rank("12B") == recognition_rank("2(f) & 12B")
    assert recognition_rank("2(f)") == (0, 0, 1)
    assert recognition_rank("Section-III") == (0, 1, 0)
    assert recognition_rank("12B") == (1, 0, 1)
    assert recognition_rank("Section-III & 12B") == (1, 1, 1)
    ordered = [
        "2(f)",
        "Section-III",
        "12B",
        "2(f) & 12B",
        "Section-III & 12B",
    ]
    ranks = [recognition_rank(status) for status in ordered]
    assert ranks == sorted(ranks)


def test_vocabulary_parses_the_spellings_the_source_prints() -> None:
    assert recognition_components("2 (f) & 12 (B)") == {"2f", "12b"}
    assert recognition_components("Section III") == {"section3"}
    assert recognition_components("2f") == {"2f"}
    assert recognition_components("NAAC A+") == set()
    assert recognition_rank("NAAC A+") is None


def test_chandigarh_shape_reconciles_to_the_combined_status() -> None:
    decision = decide_recognition(
        [
            RecognitionRow(1, "2(f)", "Chandigarh University", "Punjab"),
            RecognitionRow(2, "2(f) & 12B", "Chandigarh University", "Punjab"),
        ]
    )
    assert decision.action == "supersede"
    assert decision.winner_id == 2
    assert decision.superseded_ids == (1,)


def test_iiit_shape_reconciles_to_section_iii_and_12b() -> None:
    decision = decide_recognition(
        [
            RecognitionRow(10, "Section-III & 12B", "IIIT", "Telangana"),
            RecognitionRow(11, "Section-III", "IIIT", "Telangana"),
            RecognitionRow(12, "2(f)", "IIIT", "Telangana"),
        ]
    )
    assert decision.action == "supersede"
    assert decision.winner_id == 10
    assert decision.superseded_ids == (11, 12)


def test_state_conflict_goes_to_review_instead_of_picking() -> None:
    rows = [
        RecognitionRow(20, "2(f)", "Sri Venkateswara College", "Delhi"),
        RecognitionRow(21, "2(f) & 12B", "Sri Venkateswara College", "Andhra Pradesh"),
    ]
    assert identity_conflict(rows) == "state_conflict"
    decision = decide_recognition(rows)
    assert decision.action == "needs_review"
    assert decision.reason == "state_conflict"
    assert decision.winner_id is None
    assert decision.superseded_ids == ()


def test_institution_name_conflict_goes_to_review() -> None:
    decision = decide_recognition(
        [
            RecognitionRow(30, "Section-III", "IIIT Hyderabad", "Telangana"),
            RecognitionRow(31, "2(f)", "IIIT Delhi", "Delhi"),
        ]
    )
    assert decision.action == "needs_review"
    assert decision.reason in {"state_conflict", "institution_name_conflict"}

    same_state = [
        RecognitionRow(32, "Section-III", "IIIT Hyderabad", "Telangana"),
        RecognitionRow(33, "2(f)", "IIIT Delhi", "Telangana"),
    ]
    assert identity_conflict(same_state) == "institution_name_conflict"
    assert decide_recognition(same_state).action == "needs_review"


def test_unrecognised_status_goes_to_review_instead_of_ranking_it_low() -> None:
    decision = decide_recognition(
        [
            RecognitionRow(40, "2(f)", "Alpha University", "Kerala"),
            RecognitionRow(41, "New UGC Category", "Alpha University", "Kerala"),
        ]
    )
    assert decision.action == "needs_review"
    assert decision.reason == "unrecognised_status"


def test_unknown_identity_is_not_a_conflict() -> None:
    # Legacy rows carry no row identity; absence is unknown, never a mismatch.
    decision = decide_recognition(
        [
            RecognitionRow(50, "2(f)"),
            RecognitionRow(51, "Section-III"),
        ]
    )
    assert decision.action == "supersede"
    assert decision.winner_id == 51


def test_single_row_is_kept() -> None:
    decision = decide_recognition([RecognitionRow(60, "2(f)")])
    assert decision.action == "keep"
    assert decision.superseded_ids == ()


def test_tie_prefers_more_explicit_then_newer_claim() -> None:
    decision = decide_recognition(
        [
            RecognitionRow(70, "12B", "Alpha University", "Kerala"),
            RecognitionRow(71, "2(f) & 12B", "Alpha University", "Kerala"),
        ]
    )
    assert decision.winner_id == 71

    same_status = decide_recognition(
        [
            RecognitionRow(72, "2(f)", "Alpha University", "Kerala"),
            RecognitionRow(73, "2(f)", "Alpha University", "Kerala"),
        ]
    )
    assert same_status.winner_id == 73
    assert same_status.superseded_ids == (72,)
