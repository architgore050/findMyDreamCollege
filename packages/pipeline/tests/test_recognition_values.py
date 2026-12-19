"""Recognition wording normalisation (pure).

The drained corpus prints the regulator's own vocabulary as a claim value:
``2(f)``, ``2(f) & 12B``, ``Section-III``, ``Section-III & 12B``, NAAC grade
sentences, Hindi prose. The scoring transform only knows
``recognised/conditional/unrecognised/unknown`` (and the grade map), so the
wording is parsed once here; these tests pin the five measured shapes and the
dedupe identity.
"""

from __future__ import annotations

from fmd.recognition import (
    NAAC_GRADE_PREDICATE,
    ParsedRecognition,
    choose_recognition_claim,
    dedupe_recognition_claims,
    grade_token,
    parse_recognition_value,
    raw_recognition_value,
    recognition_components,
    recognition_grade,
    recognition_predicate,
    recognition_rank,
)


def test_ugc_components_all_read_as_recognised() -> None:
    # 12(B) implies 2(f); Section-III is a separate recognised status (deemed
    # university). None of them is a programme approval.
    cases = {
        "2(f)": {"2f"},
        "2(f) & 12B": {"2f", "12b"},
        "Section-III": {"section3"},
        "Section-III & 12B": {"2f", "12b", "section3"},
    }
    for wording, components in cases.items():
        parsed = parse_recognition_value(wording)
        assert parsed.kind == "recognised", wording
        assert parsed.value == "recognised", wording
        assert parsed.transform == "recognition_status", wording
        assert parsed.components == components, wording
        assert parsed.raw == wording


def test_naac_grade_wording_routes_to_the_grade_transform() -> None:
    parsed = parse_recognition_value("Accredited by the NAAC with an 'A' Grade")
    assert parsed.kind == "naac_grade"
    assert parsed.value == "A"
    assert parsed.transform == "naac_grade"

    # A multi-character grade is never truncated to its letter.
    sentence = "The University has been accredited by NAAC as grade 'B+'"
    assert parse_recognition_value(sentence).value == "B+"
    assert parse_recognition_value("B+ Grade").value == "B+"
    assert parse_recognition_value("NAAC A++").value == "A++"


def test_statutory_recognition_wordings_are_read() -> None:
    # "Deemed to be university" is the s.3 UGC status (the same fact as
    # Section-III); "Section 12 B" is the UGC central-assistance component.
    deemed = parse_recognition_value("DEEMED TO BE UNIVERSITY U/S 3 OF UGC ACT, 1956")
    assert deemed.kind == "recognised"
    assert deemed.value == "recognised"
    assert deemed.transform == "recognition_status"
    assert deemed.components == {"section3"}

    for wording, components in {
        "Section 12 B": {"2f", "12b"},
        "12 B": {"2f", "12b"},
        "Deemed University": {"section3"},
        "Deemed-to-be-University": {"section3"},
    }.items():
        parsed = parse_recognition_value(wording)
        assert parsed.kind == "recognised", wording
        assert parsed.components == components, wording


def test_grade_claims_normalise_to_naac_grade() -> None:
    """A bare grade is the grade fact; a letter in prose is never a grade."""
    assert grade_token("A+") == "A+"
    assert grade_token(" b ++ ") == "B++"
    assert grade_token("A") == "A"
    assert grade_token("2(f) & 12B") is None
    assert grade_token("Accredited by NAAC with an 'A' Grade") is None

    assert recognition_grade("A+") == "A+"
    assert recognition_grade("NAAC A Grade") == "A"
    assert recognition_grade("Section-III & 12B") is None
    assert recognition_grade("NAAC accredited") is None


def test_a_grade_in_a_recognition_slot_normalises_to_the_grade_predicate() -> None:
    """A grade is not a recognition status, whichever recognition slot prints it."""
    status = "accreditation.institution_recognition_status"
    assert recognition_predicate(status, "A+") == NAAC_GRADE_PREDICATE
    assert recognition_predicate(status, "B") == NAAC_GRADE_PREDICATE
    assert recognition_predicate(status, "2(f) & 12B") == status
    assert recognition_predicate("accreditation.recognition_status", "A") == (NAAC_GRADE_PREDICATE)


def test_unreadable_wording_is_unknown_never_a_zero() -> None:
    hindi = "नैक ने जैन विश्वभारती संस्थान को 'ए' ग्रेड प्रदान किया है।"
    for wording in (
        hindi,
        "Does your institute have a valid NAAC Accreditation? NO",
        "",
        None,
    ):
        parsed = parse_recognition_value(wording)
        assert parsed.kind == "unknown"
        assert parsed.value == "unknown"
        assert parsed.transform is None


def test_canonical_tokens_are_a_fixed_point() -> None:
    for token in ("recognised", "conditional", "unrecognised", "unknown"):
        parsed = parse_recognition_value(token)
        assert parse_recognition_value(parsed.value).value == parsed.value
    # "not recognised" is a value, not a missing one.
    assert parse_recognition_value("not recognised by UGC").value == "unrecognised"


def test_raw_wording_is_kept_in_the_qualifier() -> None:
    parsed = parse_recognition_value("Section-III & 12B")
    assert parsed.as_qualifier() == {
        "raw_value": "Section-III & 12B",
        "recognition_kind": "recognised",
        "recognition_components": ["12b", "2f", "section3"],
    }


def test_identity_is_the_printed_fact_not_the_words() -> None:
    # 12(B) already implies 2(f): the two spellings are one fact.
    assert (
        parse_recognition_value("12B").identity()
        == parse_recognition_value("2(f) & 12B").identity()
    )
    # Bare 2(f) is a weaker, different fact.
    assert (
        parse_recognition_value("2(f)").identity()
        != parse_recognition_value("2(f) & 12B").identity()
    )
    assert parse_recognition_value("A Grade").identity() == ("grade", "A")


class _Claim:
    def __init__(self, value, *, claim_id, confidence=1.0, start=0, predicate=None):
        self.predicate = predicate or "accreditation.institution_recognition_status"
        self.value = value
        self.id = claim_id
        self.confidence = confidence
        self.char_start = start
        self.qualifier = {}


def test_dedupe_keeps_one_claim_per_fact_and_the_strongest_copy() -> None:
    claims = [
        _Claim("2(f)", claim_id=1, confidence=0.8, start=10),
        _Claim("2(f)", claim_id=2, confidence=0.9, start=20),
        _Claim("12B", claim_id=3, confidence=0.5, start=30),
        _Claim("Section-III", claim_id=4, confidence=0.5, start=40),
        _Claim("A Grade", claim_id=5, confidence=0.5, start=50),
        _Claim("A Grade", claim_id=6, confidence=0.6, start=60),
    ]
    kept, dropped = dedupe_recognition_claims(claims)
    assert dropped == 2
    # One per identity: {2f}, {2f,12b}, {section3}, grade A.
    assert [claim.id for claim in kept] == [2, 3, 4, 6]
    # Order is first-appearance and the strongest copy replaced in place.
    assert kept[0].confidence == 0.9


def test_dedupe_never_touches_programme_level_claims() -> None:
    claims = [
        _Claim(
            "recognised",
            claim_id=1,
            predicate="accreditation.recognition_status",
        ),
        _Claim(
            "recognised",
            claim_id=2,
            predicate="accreditation.recognition_status",
        ),
    ]
    kept, dropped = dedupe_recognition_claims(claims)
    assert [claim.id for claim in kept] == [1, 2]
    assert dropped == 0


def test_raw_recognition_value_prefers_the_qualifier() -> None:
    claim = _Claim("recognised", claim_id=1)
    claim.qualifier = {"raw_value": "2(f) & 12B"}
    assert raw_recognition_value(claim) == "2(f) & 12B"
    legacy = _Claim("2(f)", claim_id=2)
    assert raw_recognition_value(legacy) == "2(f)"


def test_components_vocabulary_tolerates_printed_spellings() -> None:
    assert recognition_components("2 (f) & 12 (B)") == {"2f", "12b"}
    assert recognition_components("Section III") == {"section3"}
    assert isinstance(parse_recognition_value("2f"), ParsedRecognition)


def test_recognition_rank_puts_status_over_grade_and_unreadable_last() -> None:
    assert recognition_rank("Section-III & 12B") == 0
    assert recognition_rank("A++") == 1
    assert recognition_rank("Accredited by NAAC with an 'A' Grade") == 1
    assert recognition_rank("NAAC accredited") is None
    assert recognition_rank("Established under the State Universities Act") is None


def _picker_pool(*claims: dict) -> tuple[tuple[list[dict], tuple[str, ...]],]:
    predicate = "accreditation.institution_recognition_status"
    return (([dict(claim, predicate=predicate) for claim in claims], (predicate,)),)


def _pick(pool):
    return choose_recognition_claim(
        pool,
        predicate_of=lambda claim: claim["predicate"],
        order=lambda claim: claim["order"],
        rank=lambda claim: recognition_rank(claim["value"]),
    )


def test_choose_recognition_claim_prefers_a_status_over_a_newer_grade() -> None:
    chosen, fallback = _pick(
        _picker_pool(
            {"value": "A++", "id": 2, "order": 2},
            {"value": "Section-III & 12B", "id": 1, "order": 1},
        )
    )
    assert chosen["id"] == 1
    assert fallback["id"] == 2


def test_choose_recognition_claim_never_stops_at_an_unreadable_claim() -> None:
    chosen, _ = _pick(
        _picker_pool(
            {"value": "Established under the State Universities Act", "id": 3, "order": 3},
            {"value": "2(f)", "id": 1, "order": 1},
        )
    )
    assert chosen["id"] == 1


def test_choose_recognition_claim_keeps_a_fallback_when_nothing_is_readable() -> None:
    chosen, fallback = _pick(
        _picker_pool(
            {"value": "NAAC accredited", "id": 3, "order": 3},
            {"value": "Established under the State Universities Act", "id": 2, "order": 2},
        )
    )
    assert chosen is None
    # The highest-priority pool's best claim, so UNKNOWN still names a real id.
    assert fallback["id"] == 3


def test_materialisation_and_scoring_use_the_same_recognition_claim_picker() -> None:
    """One implementation ranks recognition claims for both paths."""
    from fmd.ingest import programmes
    from fmd.score import sub_scores

    assert (
        programmes.choose_recognition_claim
        is sub_scores.choose_recognition_claim
        is choose_recognition_claim
    )
