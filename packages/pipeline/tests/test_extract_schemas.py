"""Quote-first guided JSON: the model never emits values, units or offsets."""

from __future__ import annotations

import json
import re

import pytest
from pydantic import ValidationError

from fmd.extract.prompts import PROMPTS_DIR, Prompt, load_prompt, prompt_versions
from fmd.extract.schemas import (
    FAMILIES,
    AbstainFlag,
    Accreditation,
    ExtractedField,
    FamilyDocument,
    FieldSpec,
    SeatMatrix,
    UnknownFamily,
    predicate_specs,
    schema_for,
)

ANTI_INFLATION_MARKERS = (
    "Quote verbatim",
    "Never guess",
    "Never compute, convert or infer",
    "No scores",
)


def test_every_family_declares_a_real_prompt_file_history_with_labels() -> None:
    """Prompt completeness, enforced generally.

    For every family: the declared (latest) prompt_version is a real file at
    prompts/<family>/<version>.md, every earlier version still exists, the
    history is contiguous v1..vN with no phantom gaps, no file is empty, and
    the version label in the body matches the filename.
    """
    for family in FAMILIES:
        versions = prompt_versions(family)
        assert versions, f"{family} must ship at least one prompt file"
        contiguous = [f"v{index}" for index in range(1, len(versions) + 1)]
        assert versions == contiguous, (
            f"{family} prompt history must be contiguous v1..vN with every "
            f"earlier version kept; got {versions}"
        )
        for version in versions:
            prompt = load_prompt(family, version)
            assert prompt.path == PROMPTS_DIR / family / f"{version}.md"
            assert prompt.path.is_file(), f"{family}/{version}.md must be a real file"
            assert prompt.text.strip(), f"{family}/{version}.md must not be empty"
            assert prompt.version in prompt.text, (
                f"{family}/{version}.md must carry its version label in the body"
            )
        latest = load_prompt(family)
        assert latest.version == versions[-1]
        assert latest.path == PROMPTS_DIR / family / f"{latest.version}.md"
        assert latest.path.is_file()


def test_every_family_keeps_v1_v2_and_tabular_families_add_their_next_version() -> None:
    # The structured-abstain wave bumped every family by one: the prompt now
    # teaches the four abstain reason codes. Older versions stay loadable for
    # replaying historical extractions. accreditation keeps family-scope's
    # scope-explicit v3 and the integration's v4 as history and ships v5, the
    # reviewed prompt that tightens the abstain contract on top of those scope
    # rules (every null flagged, no bare null). The abstain-template fix bumped
    # every remaining family once more: the same reviewed contract replaces the
    # contradictory "readable-but-unusable is not_visible" sentence.
    latest = {
        "accreditation": "v13",
        "cost_of_living": "v5",
        "curriculum": "v10",
        "exam_notification": "v8",
        "fee_structure": "v9",
        "placement_report": "v8",
        "seat_matrix": "v10",
    }
    for family in FAMILIES:
        versions = prompt_versions(family)
        assert {"v1", "v2"}.issubset(set(versions)), f"{family} must keep v1 and v2"
        prompt = load_prompt(family)
        expected = latest[family]
        assert prompt.version == expected, f"{family} latest prompt must be {expected}"
        for marker in ANTI_INFLATION_MARKERS:
            assert marker in prompt.text, f"{family}/{prompt.version} is missing {marker!r}"
        assert "<<<" not in prompt.text
        assert "not_in_source" in prompt.text
        assert "not_visible" in prompt.text
        assert "not_requested" in prompt.text
        assert "extraction_failed" in prompt.text
        assert prompt.path.is_file()
    for family in ("fee_structure",):
        prompt = load_prompt(family, "v3")
        assert "context" in prompt.text
        assert "together they must identify exactly one location" in prompt.text
        wave_prompt = load_prompt(family, "v4")
        assert "context" in wave_prompt.text
        assert "together they must identify exactly one location" in wave_prompt.text


def test_fee_structure_v8_prompt_quotes_bare_amounts_and_one_amount_per_claim() -> None:
    prompt = load_prompt("fee_structure", "v8")
    flattened = " ".join(prompt.text.split()).lower()

    for marker in (
        "quote a bare amount even when its currency or period is unprinted",
        "never invent a currency or a period",
        "exactly one category and one amount per claim",
        "ambiguous_money",
        "unparseable_unit",
        "missing_period",
    ):
        assert " ".join(marker.split()).lower() in flattened, (
            f"fee_structure@v8 is missing the recall root {marker!r}"
        )
    # v7 stays on disk untouched for historical replay.
    assert load_prompt("fee_structure", "v7").path.name == "v7.md"


SEAT_SEMANTICS_CONTRACT_MARKERS = (
    "seats.intake",
    "seats.total",
    "sanctioned intake capacity printed for ONE programme row at ONE institution",
    "ONLY for a total the document itself states as a total",
    "Never copy one into the other",
    "a row value is not a total, and a total is not one programme's intake",
    "`aggregate_seats` is null",
)


def test_seat_matrix_v5_states_the_intake_vs_aggregate_split() -> None:
    """The v5 prompt is where the extractor learns the seat-semantics split."""
    prompt = load_prompt("seat_matrix", "v5")
    flattened = " ".join(prompt.text.split()).lower()
    for marker in SEAT_SEMANTICS_CONTRACT_MARKERS:
        assert " ".join(marker.split()).lower() in flattened, (
            f"seat_matrix@v5 is missing the split statement {marker!r}"
        )
    # The v4/v3 row-context contract survives the split.
    for version in ("v3", "v4", "v5"):
        wave_prompt = load_prompt("seat_matrix", version)
        assert "context" in wave_prompt.text
        assert "together they must identify exactly one location" in wave_prompt.text


PROGRAMME_TOTAL_MARKERS = (
    "FOR THIS PROGRAMME",
    "institution-wide",
    "NOT a programme value",
    "never a total summed across programmes",
)


@pytest.mark.parametrize("version", ["v7", "v8", "v9"])
def test_seat_matrix_prompts_scope_the_aggregate_to_the_programme(version: str) -> None:
    """An institution-wide Total row is not one programme's aggregate."""
    prompt = load_prompt("seat_matrix", version)
    flattened = " ".join(prompt.text.split()).lower()
    for marker in PROGRAMME_TOTAL_MARKERS:
        assert " ".join(marker.split()).lower() in flattened, (
            f"seat_matrix@{version} is missing the aggregate-scope statement {marker!r}"
        )
    # The v5 intake/aggregate split survives (its aggregate sentence is the
    # one the v7 programme-scope wording replaces).
    for marker in (
        "seats.intake",
        "seats.total",
        "sanctioned intake capacity printed for ONE programme row at ONE institution",
        "Never copy one into the other",
        "a row value is not a total, and a total is not one programme's intake",
        "`aggregate_seats` is null",
    ):
        assert " ".join(marker.split()).lower() in flattened


WAVE2_CONTRACT_MARKERS = (
    "Return ONLY `quote`, `context`, `confidence`, `reason_if_null`",
    "the quote must contain the value",
    "the context must contain the row identifier",
    "together they must identify exactly one location",
    "printed currency AND the printed period",
    "year / semester / month",
    "must state its denominator, else it is null",
    "null is a correct answer",
    "Never compute, convert or infer",
    "## Worked null example",
    "## Worked table-row example",
)


def test_wave2_prompts_state_the_full_contract() -> None:
    """The wave-2 prompts say, explicitly, what the validator enforces.

    Matching is whitespace-normalised: a prompt is prose and may wrap a
    required statement across lines.
    """
    for family, version in (
        ("fee_structure", "v4"),
        ("seat_matrix", "v4"),
        ("placement_report", "v3"),
    ):
        prompt = load_prompt(family, version)
        flattened = " ".join(prompt.text.split()).lower()
        for marker in WAVE2_CONTRACT_MARKERS:
            assert " ".join(marker.split()).lower() in flattened, (
                f"{family}@{version} is missing the contract statement {marker!r}"
            )


ACCREDITATION_SCOPE_MARKERS = (
    "accreditation.institution_recognition_status",
    "accreditation.recognition_status",
    "ONLY for recognition of a NAMED PROGRAMME",
    "follow the record they are printed with",
)


@pytest.mark.parametrize("version", ["v3", "v4", "v5", "v6", "v7", "v8"])
def test_accreditation_prompts_separate_institution_and_programme_recognition(
    version: str,
) -> None:
    """True NAAC/UGC institution facts have their own field; programmes keep theirs."""
    prompt = load_prompt("accreditation", version)
    flattened = " ".join(prompt.text.split()).lower()
    for marker in ACCREDITATION_SCOPE_MARKERS:
        assert " ".join(marker.split()).lower() in flattened, (
            f"accreditation@{version} is missing the scope statement {marker!r}"
        )
    assert {"recognition_status", "institution_recognition_status"} <= set(Accreditation.SPECS)
    assert (
        Accreditation.SPECS["recognition_status"].predicate
        != Accreditation.SPECS["institution_recognition_status"].predicate
    )
    # A bare grade quoted in the institution status slot belongs to the grade
    # predicate: a grade is academic quality, not a recognition status.
    assert (
        Accreditation.SPECS["institution_recognition_status"].grade_reroute_to
        == "accreditation.naac_grade"
    )


def _json_blocks(text: str) -> list[dict[str, object]]:
    return [json.loads(block) for block in re.findall(r"```json\n(.*?)```", text, re.DOTALL)]


ABSTAIN_CODES = {"not_in_source", "not_visible", "not_requested", "extraction_failed"}


def _assert_examples_flag_every_null(
    prompt: Prompt, model: type[FamilyDocument], fields: set[str] | None = None
) -> int:
    """The abstain contract is only real if the prompt's own examples obey it.

    Every null field in a few-shot carries both a short ``reason_if_null`` and
    an ``abstain`` flag from the closed vocabulary; every non-null field
    carries neither. A bare null in an example would teach the model exactly
    the silent abstain the contract forbids. ``fields`` is the example's field
    set when the prompt predates a schema field (an old prompt stays exactly as
    it shipped). Returns the number of full examples checked.
    """
    expected = set(model.SPECS) if fields is None else set(fields)
    examples = [block for block in _json_blocks(prompt.text) if set(block) == expected]
    assert examples, f"{prompt.ref}: no few-shot example carries every field"
    for example in examples:
        model.model_validate(example)  # the examples obey the real schema
        for name, field in example.items():
            assert isinstance(field, dict), f"{name}: every field is an object, never a bare null"
            if field.get("quote") is None:
                assert field.get("reason_if_null"), f"{name}: a null must say why"
                abstain = field.get("abstain")
                assert isinstance(abstain, dict), f"{name}: a null must carry an abstain flag"
                assert abstain["reason_code"] in ABSTAIN_CODES, (
                    f"{name}: {abstain['reason_code']} is outside the closed vocabulary"
                )
                assert abstain.get("reason_text"), f"{name}: the flag needs a concrete sentence"
            else:
                assert field.get("abstain") is None, (
                    f"{name}: a quote is evidence, never suppressed"
                )
                assert field.get("reason_if_null") is None, f"{name}: a quoted field is not null"
    return len(examples)


def test_accreditation_v6_examples_flag_every_null() -> None:
    prompt = load_prompt("accreditation", "v6")
    # v6 shipped before the AISHE join key and the affiliation field: its
    # examples carry the seven fields of that version, and the historical
    # prompt is never rewritten.
    assert (
        _assert_examples_flag_every_null(
            prompt,
            Accreditation,
            fields=set(Accreditation.SPECS) - {"aishe_code", "affiliated_university"},
        )
        == 2
    )
    flattened = " ".join(prompt.text.split()).lower()
    for marker in (
        "never a bare `null`",
        "a silent null is never correct",
        "for a non-null field, `abstain` is null",
    ):
        assert " ".join(marker.split()).lower() in flattened, (
            f"accreditation@v6 is missing the abstain contract statement {marker!r}"
        )


def test_accreditation_v7_examples_flag_every_null_and_carry_the_aishe_key() -> None:
    prompt = load_prompt("accreditation", "v7")
    # v7 predates the affiliation field (v9): its examples carry that
    # version's eight fields exactly as shipped.
    assert (
        _assert_examples_flag_every_null(
            prompt, Accreditation, fields=set(Accreditation.SPECS) - {"affiliated_university"}
        )
        == 2
    )
    flattened = " ".join(prompt.text.split()).lower()
    for marker in (
        "never a bare `null`",
        "a silent null is never correct",
        "for a non-null field, `abstain` is null",
        "the aishe code is copied, never inferred",
        "exact join key",
    ):
        assert " ".join(marker.split()).lower() in flattened, (
            f"accreditation@v7 is missing the contract statement {marker!r}"
        )


ACCREDITATION_RECORD_MARKERS = (
    "A recognition field quotes a record, never a mere mention.",
    "the quote must itself name the accreditation/regulatory body",
    "a legislative or establishment clause",
    "an acknowledgement, copyright, reference or syllabus-authority mention",
    "`recognition_body` is also null when no grade, status or validity record is "
    "extracted beside it",
)


def test_accreditation_v6_requires_the_quote_to_name_the_body_or_status() -> None:
    """The measured wrong-field shapes are named in the prompt that must avoid them."""
    prompt = load_prompt("accreditation", "v6")
    flattened = " ".join(prompt.text.split()).lower()
    for marker in ACCREDITATION_RECORD_MARKERS:
        assert " ".join(marker.split()).lower() in flattened, (
            f"accreditation@v6 is missing the record contract {marker!r}"
        )
    # The four measured shapes are quoted verbatim so the model sees what not to copy.
    for shape in (
        "established through the central universities",
        "संसद के एक अधिनियम के माध्यम से",
        "विश्वविद्यालय विधेयक 2007",
        "prescribed by the indian council of agricultural research",
    ):
        assert " ".join(shape.split()).lower() in flattened, (
            f"accreditation@v6 is missing the measured wrong-field shape {shape!r}"
        )


def test_accreditation_v12_never_codes_lab_accreditation_as_recognition() -> None:
    """Doc138 self-contradiction shape: abstaining recognition as
    lab-not-programme while coding the ISO quote into
    ``institution_recognition_status`` is explicitly forbidden in v12."""
    prompt = load_prompt("accreditation", "v12")
    flattened = " ".join(prompt.text.split()).lower()
    for marker in (
        "laboratory accreditation is neither institution nor programme recognition",
        "iso 15189",
        "nabl laboratory accreditation",
        "never code such wording into `institution_recognition_status`",
        "even when the same quote is captured as `recognition_body`",
        "both recognition-status fields abstain",
    ):
        assert " ".join(marker.split()).lower() in flattened, (
            f"accreditation@v12 is missing the laboratory-scope statement {marker!r}"
        )
    # v11 stays on disk untouched for historical replay.
    assert load_prompt("accreditation", "v11").path.name == "v11.md"


ABSTAIN_TEMPLATE_PROMPTS = (
    ("cost_of_living", "v4"),
    ("curriculum", "v5"),
    ("curriculum", "v6"),
    ("exam_notification", "v5"),
    ("exam_notification", "v6"),
    ("exam_notification", "v7"),
    ("fee_structure", "v7"),
    ("fee_structure", "v8"),
    ("placement_report", "v6"),
    ("placement_report", "v7"),
    ("seat_matrix", "v8"),
)

ABSTAIN_DISTINCTION_MARKERS = (
    "absent from the document is `not_in_source`",
    "unreadable (OCR garbage, a lost page) is `not_visible`",
    "out of this document's kind or scope is `not_requested`",
    "readable but impossible to turn into one exact value and quote is `extraction_failed`",
    "An unreadable field is `not_visible`, never `extraction_failed`",
)


@pytest.mark.parametrize(("family", "version"), ABSTAIN_TEMPLATE_PROMPTS)
def test_abstain_template_prompts_teach_one_consistent_flag_contract(
    family: str, version: str
) -> None:
    """The shared abstain block states one mapping and its examples obey it.

    The old sentence called a readable-but-unusable field ``not_visible`` while
    the definitions said OCR garbage (unreadable) is ``not_visible`` and
    readable-but-uncopyable is ``extraction_failed``. The reviewed block states
    the four-way mapping explicitly, and every example flags every null.
    """
    prompt = load_prompt(family, version)
    # curriculum@v5 predates the medium/affiliation fields (v6): its examples
    # carry that version's fields exactly as shipped, never rewritten.
    example_fields = (
        set(FAMILIES[family].SPECS) - {"medium", "affiliated_university"}
        if (family, version) == ("curriculum", "v5")
        else None
    )
    _assert_examples_flag_every_null(prompt, FAMILIES[family], fields=example_fields)
    flattened = " ".join(prompt.text.split()).lower()
    for marker in ABSTAIN_DISTINCTION_MARKERS:
        assert " ".join(marker.split()).lower() in flattened, (
            f"{family}@{version} is missing the abstain distinction {marker!r}"
        )
    assert "readable-but-unusable" not in flattened, (
        f"{family}@{version} still teaches the contradictory readable-but-unusable label"
    )


PLACEMENT_DENOMINATOR_MARKERS = (
    "must be the count the source calls ELIGIBLE",
    "a batch/class strength",
    "return null flagged `not_in_source`",
    "several totals",
    "return null flagged `extraction_failed`",
    "row label or column header says eligible",
)


def test_placement_v6_asks_for_a_clear_eligible_denominator() -> None:
    """A class count is not a denominator; an ambiguous aggregate is not a pick."""
    prompt = load_prompt("placement_report", "v6")
    flattened = " ".join(prompt.text.split()).lower()
    for marker in PLACEMENT_DENOMINATOR_MARKERS:
        assert " ".join(marker.split()).lower() in flattened, (
            f"placement_report@v6 is missing the denominator statement {marker!r}"
        )
    # The measured shape is quoted in the aggregate-table trap.
    assert "Undergraduate: all 267 students" in prompt.text
    # The v5 contract survives the bump.
    for marker in WAVE2_CONTRACT_MARKERS:
        assert " ".join(marker.split()).lower() in flattened


def test_placement_v7_forbids_joining_header_fragments_to_values() -> None:
    """The measured loss: a quote like 'Rs. 300000' is never printed anywhere."""
    prompt = load_prompt("placement_report", "v7")
    flattened = " ".join(prompt.text.split()).lower()
    for marker in (
        "the joined string is not printed anywhere",
        "quote only the value cell exactly as printed",
        "do not prepend `rs.`, `inr`, `lpa`",
        "put the column header or caption in `context`",
        "`(lpa)` is lakhs per annum",
        "capture the printed period phrase in `salary_period` even when it repeats",
        "a salary column is a salary even when no eligible/placed count is printed",
    ):
        assert " ".join(marker.split()).lower() in flattened, (
            f"placement_report@v7 is missing the shared-header statement {marker!r}"
        )
    # The v6 denominator contract survives the bump.
    for marker in PLACEMENT_DENOMINATOR_MARKERS:
        assert " ".join(marker.split()).lower() in flattened


def test_v2_prompts_still_load_for_the_row_scoped_families() -> None:
    prompt = load_prompt("seat_matrix", "v2")
    assert prompt.ref == "seat_matrix@v2"
    assert "context" not in prompt.text  # v2 predates the row-scoped contract


def test_v1_prompts_still_load() -> None:
    prompt = load_prompt("placement_report", "v1")
    assert prompt.version == "v1"
    assert "char_start" in prompt.text  # retained for replay of historical runs
    assert prompt.ref == "placement_report@v1"


def test_prompts_are_files_not_inline_strings() -> None:
    prompt = load_prompt("placement_report")
    assert prompt.path.parent.name == "placement_report"
    assert prompt.path.parent.parent == PROMPTS_DIR
    assert prompt.sha256 == load_prompt("placement_report", "v8").sha256


def test_unknown_prompt_version_fails_with_available_versions() -> None:
    with pytest.raises(LookupError) as excinfo:
        load_prompt("placement_report", "v99")
    assert "v1" in str(excinfo.value)
    assert "v2" in str(excinfo.value)


def test_every_schema_field_is_nullable_and_carries_only_the_quote_shape() -> None:
    for family, model in FAMILIES.items():
        document = model()
        assert set(ExtractedField.model_fields) == {
            "quote",
            "context",
            "confidence",
            "reason_if_null",
            "abstain",
        }
        for name, _spec, extracted in document.fields():
            assert extracted is None, f"{family}.{name} must default to null"
            json_schema = model.model_json_schema()["properties"][name]
            assert any("null" in option.get("type", "") for option in json_schema.get("anyOf", []))


def test_context_is_optional_and_never_carries_a_value() -> None:
    field_schema = ExtractedField.model_json_schema()
    assert "context" in field_schema["properties"]
    assert field_schema["properties"]["context"]["default"] is None
    # A recorded v2 payload with no context still validates: the contract is additive.
    assert ExtractedField(quote="20").context is None
    field = ExtractedField(quote="20", context="Stanley Medical College, Chennai")
    assert field.context == "Stanley Medical College, Chennai"
    assert not hasattr(field, "value")


def test_guided_json_schema_does_not_force_a_value() -> None:
    schema = FAMILIES["fee_structure"].model_json_schema()
    tuition = schema["properties"]["tuition_amount"]
    assert tuition["default"] is None
    assert any(option.get("type") == "null" for option in tuition["anyOf"])


def test_guided_json_schema_forbids_model_supplied_offsets_and_values() -> None:
    field_schema = ExtractedField.model_json_schema()
    assert set(field_schema["properties"]) == {
        "quote",
        "context",
        "confidence",
        "reason_if_null",
        "abstain",
    }
    assert "char_start" not in field_schema["properties"]
    assert "value" not in field_schema["properties"]
    assert field_schema["additionalProperties"] is False


@pytest.mark.parametrize(
    "reason", ["not_in_source", "not_visible", "not_requested", "extraction_failed"]
)
def test_abstain_flag_round_trips_for_every_reason(reason: str) -> None:
    field = ExtractedField(
        quote=None,
        reason_if_null="why",
        abstain=AbstainFlag(
            reason_code=reason,  # type: ignore[arg-type]
            reason_text="one concrete sentence",
            pages_examined=[1, 3],
        ),
    )
    payload = field.model_dump()
    assert payload["abstain"]["reason_code"] == reason
    assert ExtractedField.model_validate(payload) == field
    # The flag is metadata: it never turns into a value or an offset.
    assert payload["quote"] is None
    assert "value" not in payload


def test_abstain_reason_is_a_closed_vocabulary() -> None:
    with pytest.raises(ValidationError):
        AbstainFlag(reason_code="looked_wrong")  # type: ignore[arg-type]


def test_abstain_flag_rejects_extra_keys_and_never_carries_a_value() -> None:
    with pytest.raises(ValidationError):
        AbstainFlag(reason_code="not_in_source", value=0)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ExtractedField(quote="120", abstain={"reason_code": "nope"})


def test_extra_fields_are_rejected_by_the_schema() -> None:
    with pytest.raises(ValidationError):
        ExtractedField(value=1, quote="120")
    with pytest.raises(ValidationError):
        FAMILIES["fee_structure"](hallucinated_field=ExtractedField(quote="120"))


def test_predicate_vocabulary_is_registry_compatible() -> None:
    specs = predicate_specs()
    assert specs["placement.eligible_count"].unit_kind == "count"
    assert specs["salary.median"].period == "per_year"
    assert specs["salary.median"].period_required is True
    assert specs["salary.median"].period_source == "salary_period"
    assert specs["fee.tuition"].unit_kind == "money"
    assert specs["fee.tuition"].period_required is True
    assert specs["fee.tuition"].period_source == "fee_period"
    assert specs["fee.mess"].unit_kind == "money"
    assert specs["fee.mess"].period_required is True
    assert specs["fee.other"].unit_kind == "money"
    assert specs["fee.period"].unit_kind == "text"
    assert specs["seats.admitted"].unit_kind == "count"
    assert specs["seats.duration_months"].unit_kind == "months"
    # The seat-semantics split: the row-scoped intake and the document-stated
    # aggregate are two different fields with two different predicates.
    assert specs["seats.intake"].unit_kind == "count"
    assert specs["seats.total"].unit_kind == "count"
    assert "intake" in SeatMatrix.SPECS and "aggregate_seats" in SeatMatrix.SPECS
    assert "total_seats" not in SeatMatrix.SPECS  # the ambiguous name is gone
    assert specs["placement.salary_period"].unit_kind == "text"
    assert specs["placement.recruiters_count"].unit_kind == "count"
    assert specs["placement.rate"].is_rate is True
    assert specs["placement.rate"].denominator_field == "eligible_count"
    assert specs["accreditation.naac_grade"].unit_kind == "grade"
    assert specs["exam.requires_travel"].unit_kind == "boolean"
    assert all("." in predicate for predicate in specs)


def test_schema_for_reports_known_families() -> None:
    assert schema_for("placement_report") is FAMILIES["placement_report"]
    with pytest.raises(UnknownFamily) as excinfo:
        schema_for("no_such_family")
    assert "placement_report" in str(excinfo.value)


def test_family_models_declare_their_specs_before_use() -> None:
    for family, model in FAMILIES.items():
        assert issubclass(model, FamilyDocument)
        assert FAMILIES[model.FAMILY] is model
        assert family == model.FAMILY
        model.validate_schema()


def test_accreditation_v8_keeps_a_printed_negative_answer_as_a_value() -> None:
    """A printed NO is evidence: the model must quote it, never abstain."""
    prompt = load_prompt("accreditation", "v8")
    flattened = " ".join(prompt.text.split()).lower()
    for marker in (
        "a printed negative answer is a value, never an abstain",
        "does your institute have a valid naac accreditation? no",
        "institution_recognition_status",
        "records the negative polarity",
    ):
        assert " ".join(marker.split()).lower() in flattened, (
            f"accreditation@v8 is missing the negative-answer statement {marker!r}"
        )
    # v8 predates the affiliation field (v9): examples carry v8's fields.
    assert (
        _assert_examples_flag_every_null(
            prompt, Accreditation, fields=set(Accreditation.SPECS) - {"affiliated_university"}
        )
        == 2
    )


def test_accreditation_v9_asks_for_the_printed_affiliation_only() -> None:
    """Affiliation is a printed university name, never the issuing body."""
    prompt = load_prompt("accreditation", "v9")
    flattened = " ".join(prompt.text.split()).lower()
    for marker in (
        "all nine fields",
        "affiliation is the printed university name, never the issuing body",
        "accreditation.affiliated_university",
        "never an affiliation",
    ):
        assert " ".join(marker.split()).lower() in flattened, (
            f"accreditation@v9 is missing the affiliation statement {marker!r}"
        )
    # The v8 contract survives the bump, examples included.
    assert "a printed negative answer is a value, never an abstain" in flattened
    assert _assert_examples_flag_every_null(prompt, Accreditation) == 2


def test_every_family_schema_version_is_a_stable_distinct_digest() -> None:
    """The producer-stamp schema version: one content digest per family."""
    versions = {family: model.schema_version() for family, model in FAMILIES.items()}
    for family, version in versions.items():
        assert re.fullmatch(r"[0-9a-f]{64}", version), f"{family}: stamp must be a sha256 digest"
        # Stable: recomputing on the same code gives the same stamp, so a stored
        # row can be compared against current code by equality alone.
        assert FAMILIES[family].schema_version() == version
    assert len(set(versions.values())) == len(versions), "families must not share a stamp"


class _StampProbe(FamilyDocument):
    FAMILY = "stamp_probe"
    SPECS = {"amount": FieldSpec("probe.amount", unit_kind="count")}

    amount: ExtractedField | None = None


class _StampProbeSameSpecs(FamilyDocument):
    FAMILY = "stamp_probe"
    SPECS = {"amount": FieldSpec("probe.amount", unit_kind="count")}

    amount: ExtractedField | None = None


class _StampProbeChangedSpec(FamilyDocument):
    FAMILY = "stamp_probe"
    SPECS = {"amount": FieldSpec("probe.amount", unit_kind="money", unit_required=True)}

    amount: ExtractedField | None = None


def test_schema_version_changes_iff_the_specs_change() -> None:
    """Identical specs stamp identically; any spec change moves the stamp.

    This is the property the extraction producer stamp relies on: a spec edit
    without a prompt bump becomes visible in stored rows with no manual
    version bump to forget.
    """
    assert _StampProbe.schema_version() == _StampProbeSameSpecs.schema_version()
    assert _StampProbe.schema_version() != _StampProbeChangedSpec.schema_version()


def test_seat_matrix_v9_prefers_intake_over_an_empty_aggregate() -> None:
    """An empty `intake` never promotes a programme row value to an aggregate."""
    prompt = load_prompt("seat_matrix", "v9")
    flattened = " ".join(prompt.text.split()).lower()
    for marker in (
        "when a number could fill either and `intake` is still null, it fills `intake`",
        "an empty field never promotes a row value to an aggregate",
    ):
        assert " ".join(marker.split()).lower() in flattened, (
            f"seat_matrix@v9 is missing the intake-first statement {marker!r}"
        )
