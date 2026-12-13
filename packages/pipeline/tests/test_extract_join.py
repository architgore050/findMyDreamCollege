"""Exact AISHE-code join: one code, one entity, never a guess."""

from __future__ import annotations

import pytest

from fmd.db.repositories import ClaimCreate
from fmd.extract.join import apply_aishe_join, resolve_aishe_join
from fmd.identifiers import (
    find_aishe_codes,
    find_institute_codes,
    find_nirf_institute_ids,
    normalise_aishe_code,
)

TEXT = "AISHE Code: U-0523\nGrade: A+\n"


def _claim(
    predicate: str,
    value: object,
    quote: str,
    *,
    entity_id: int = 3,
    qualifier: dict | None = None,
) -> ClaimCreate:
    start = TEXT.index(quote)
    return ClaimCreate(
        extraction_id=1,
        entity_id=entity_id,
        predicate=predicate,
        value=value,
        quote=quote,
        char_start=start,
        char_end=start + len(quote),
        qualifier=qualifier,
    )


def _aishe_claim(entity_id: int = 3) -> ClaimCreate:
    return _claim("accreditation.aishe_code", "U-0523", "AISHE Code: U-0523", entity_id=entity_id)


def _grade_claim(entity_id: int = 3) -> ClaimCreate:
    return _claim("accreditation.naac_grade", "A+", "Grade: A+", entity_id=entity_id)


class Lookup:
    def __init__(self, matches: dict[str, list[int]]) -> None:
        self.matches = matches
        self.asked: list[str] = []

    def __call__(self, code: str) -> list[int]:
        self.asked.append(code)
        return list(self.matches.get(code, []))


# ------------------------------------------------------------------ normalisation


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("U-0523", "U-0523"),
        ("U0523", "U-0523"),
        (" u 0523 ", "U-0523"),
        ("AISHE Code: C-12345", "C-12345"),
        ("S–12", "S-12"),
        ("U.0523", "U-0523"),
    ],
)
def test_one_code_normalises_to_the_canonical_form(printed: str, expected: str) -> None:
    assert normalise_aishe_code(printed) == expected


@pytest.mark.parametrize(
    "printed",
    [None, "", "AISHE Code", "U-", "-0523", "U-0523 and C-999", "12345"],
)
def test_no_code_or_several_codes_is_not_a_key(printed: str | None) -> None:
    assert normalise_aishe_code(printed) is None


def test_find_aishe_codes_keeps_every_printed_code() -> None:
    assert find_aishe_codes("U-0523; C 999") == ["U-0523", "C-999"]


def test_nirf_bracket_id_is_an_institute_code_not_an_aishe_code() -> None:
    """``[IR-E-U-1389]`` must never be read as AISHE ``U-1389``: that joins wrongly."""
    printed = "St. Xavier College [IR-E-U-1389]"

    assert find_nirf_institute_ids(printed) == ["IR-E-U-1389"]
    assert find_aishe_codes(printed) == []
    assert normalise_aishe_code(printed) is None
    assert find_institute_codes(printed) == [("nirf", "IR-E-U-1389")]


def test_institute_codes_keep_printed_order_and_both_kinds() -> None:
    printed = "AISHE Code: U-0523 [IR-E-U-1389]"

    assert find_institute_codes(printed) == [
        ("aishe", "U-0523"),
        ("nirf", "IR-E-U-1389"),
    ]
    # The AISHE normaliser still sees exactly the one real AISHE code.
    assert find_aishe_codes(printed) == ["U-0523"]


def test_nirf_id_is_recognised_with_or_without_brackets() -> None:
    """The bracket is punctuation; the bare table-cell form is the same id."""
    assert find_nirf_institute_ids("ranked at IR-E-U-1389") == ["IR-E-U-1389"]
    assert find_institute_codes("ranked at IR-E-U-1389") == [("nirf", "IR-E-U-1389")]
    # And it is still never read as an AISHE code.
    assert find_aishe_codes("ranked at IR-E-U-1389") == []


# ------------------------------------------------------------------ resolution


def test_exact_match_reattributes_every_claim_and_records_provenance() -> None:
    lookup = Lookup({"U-0523": [42]})
    claims = [_aishe_claim(), _grade_claim()]

    join = resolve_aishe_join(claims, lookup=lookup, snapshot_id=7, document_id=9)

    assert lookup.asked == ["U-0523"]
    assert join.status == "matched"
    assert join.entity_id == 42
    assert join.code == "U-0523"
    assert join.previous_entity_ids == (3,)
    assert join.changed is True
    assert (join.char_start, join.char_end) == (0, len("AISHE Code: U-0523"))
    assert join.quote == "AISHE Code: U-0523"
    structure = join.as_structure()
    assert structure["snapshot_id"] == 7
    assert structure["document_id"] == 9
    assert structure["span"] == {
        "char_start": 0,
        "char_end": len("AISHE Code: U-0523"),
        "quote": "AISHE Code: U-0523",
    }

    joined = apply_aishe_join(claims, join)
    assert {claim.entity_id for claim in joined} == {42}
    for claim in joined:
        assert claim.qualifier["aishe_join"]["status"] == "matched"
        assert claim.qualifier["aishe_join"]["entity_id"] == 42
        assert claim.qualifier["aishe_join"]["document_id"] == 9


def test_no_match_leaves_the_entity_unknown_and_moves_nothing() -> None:
    claims = [_aishe_claim(), _grade_claim()]

    join = resolve_aishe_join(claims, lookup=Lookup({}), snapshot_id=7, document_id=9)

    assert join.status == "unmatched"
    assert join.entity_id is None
    assert join.candidate_entity_ids == ()
    assert join.as_structure()["entity_id"] is None
    joined = apply_aishe_join(claims, join)
    assert [claim.entity_id for claim in joined] == [3, 3]
    # Only the code claim carries the failed join, where it happened.
    assert joined[0].qualifier["aishe_join"]["status"] == "unmatched"
    assert joined[1].qualifier is None


def test_duplicate_aishe_codes_are_ambiguous_and_choose_nothing() -> None:
    claims = [_aishe_claim(), _grade_claim()]

    join = resolve_aishe_join(
        claims, lookup=Lookup({"U-0523": [11, 12]}), snapshot_id=7, document_id=9
    )

    assert join.status == "ambiguous"
    assert join.entity_id is None
    assert join.candidate_entity_ids == (11, 12)
    joined = apply_aishe_join(claims, join)
    assert [claim.entity_id for claim in joined] == [3, 3]
    assert joined[0].qualifier["aishe_join"]["candidate_entity_ids"] == [11, 12]


def test_two_distinct_printed_codes_are_ambiguous() -> None:
    claims = [
        _aishe_claim(),
        ClaimCreate(
            extraction_id=1,
            entity_id=3,
            predicate="accreditation.aishe_code",
            value="C-999",
            quote="C-999",
            char_start=30,
            char_end=35,
        ),
    ]

    join = resolve_aishe_join(claims, lookup=Lookup({}), snapshot_id=7, document_id=9)

    assert join.status == "ambiguous"
    assert join.codes == ("C-999", "U-0523")
    assert join.entity_id is None


def test_no_aishe_claim_is_no_code() -> None:
    join = resolve_aishe_join([_grade_claim()], lookup=Lookup({}), snapshot_id=7)

    assert join.status == "no_code"
    assert join.code_claims == 0


def test_a_quote_without_a_code_is_invalid_not_a_key() -> None:
    claims = [_claim("accreditation.aishe_code", "AISHE Code", "AISHE Code: U-0523")]

    join = resolve_aishe_join(claims, lookup=Lookup({}), snapshot_id=7, document_id=9)

    # The claim's value is not a code even though its span contains one: the
    # value is what was derived for the field, never a re-parse of the quote.
    assert join.status == "invalid_code"
    assert join.unparsed == ("AISHE Code",)


def test_a_span_printing_two_codes_is_not_one_key() -> None:
    """The narrowed value must not hide a second code inside the span."""
    claim = ClaimCreate(
        extraction_id=1,
        entity_id=3,
        predicate="accreditation.aishe_code",
        value="U-0523",
        quote="U-0523 / C-999",
        char_start=0,
        char_end=len("U-0523 / C-999"),
    )

    join = resolve_aishe_join([claim], lookup=Lookup({"U-0523": [1]}), snapshot_id=7)

    assert join.status == "invalid_code"
    assert join.entity_id is None


def test_a_match_on_the_planned_entity_is_recorded_as_unchanged() -> None:
    join = resolve_aishe_join(
        [_aishe_claim(entity_id=42)], lookup=Lookup({"U-0523": [42]}), snapshot_id=7
    )

    assert join.status == "matched"
    assert join.changed is False
