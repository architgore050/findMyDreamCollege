"""Second-pass verifier tests (offline, deterministic, no network)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fmd.extract.pipeline import build_router
from fmd.verify.casefile import evaluate_fixture_dir, load_case, run_case
from fmd.verify.metrics import verification_metrics
from fmd.verify.policy import VerifyPolicy, cost_per_1k_claims
from fmd.verify.prompts import PROMPTS_DIR, load_prompt, prompt_versions
from fmd.verify.runner import record_summary, verify_pending
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView, VerificationRun
from fmd.verify.verifier import (
    Verifier,
    bounded_window,
    bundle_claims,
    field_payload,
    seed_span,
)

TESTS = Path(__file__).parent
CASE_DIR = TESTS / "fixtures" / "verify" / "fabrication_v1"
ROW_CASE_DIR = TESTS / "fixtures" / "verify" / "row_context_v2"
REJECTIONS_CASE_DIR = TESTS / "fixtures" / "verify" / "verification_rejections_v1"
AFFILIATION_CASE_DIR = TESTS / "fixtures" / "verify" / "affiliation_v1"
GARBLED_CASE_DIR = TESTS / "fixtures/verify" / "garbled_name_v1"
REGISTRATION_CASE_DIR = TESTS / "fixtures" / "verify" / "registration_window_v1"
KEY_RE = re.compile(r'"key":\s*"([^"]+)"')

STANLEY = "Govt. Stanley Medical College & Hospital, Chennai - 600 001"
CHENGALPATTU = "Chengalpattu Medical College & Hospital, Chengalpattu- 603 001"
MLT_LABEL = "3. B.Sc. Medical Laboratory Technology"
MLT_QUOTE = f"{MLT_LABEL}\n20"

#: The Stanley/Chengalpattu shape, small enough to assert on directly. The same
#: label and the same number print under two institutions' blocks; only the row
#: context tells them apart.
ROW_PAGE = (
    "SEAT MATRIX FOR THE A.Y. 2024-2025\n"
    "S.N Name of the Institution Course Intake\n"
    "1 Madras Medical College, Chennai - 600 003\n"
    "2. B.Sc Radiotherapy Technology\n20\n"
    f"2 {STANLEY}\n"
    f"{MLT_QUOTE}\n"
    f"3 {CHENGALPATTU}\n"
    "1. B.Sc. Medical Laboratory Technology\n20\n"
)


class ScriptedRouter:
    """Deterministic provider stub that records the exact prompts it saw."""

    def __init__(self, verdict: Any) -> None:
        self.verdict = verdict
        self.calls: list[dict[str, Any]] = []

    def call(self, purpose, schema, system, user, input_ref):
        keys = KEY_RE.findall(user)
        self.calls.append({"system": system, "user": user, "keys": keys})
        verdicts = self.verdict(keys, bool(re.search(r"PREVIOUS VERDICT", user)), len(self.calls))
        payload = {
            "judgements": [
                {"key": key, "verdict": verdicts[key], "reason": "scripted"} for key in keys
            ]
        }
        return VerdictBundle.model_validate(payload)


def _policy(**overrides: Any) -> VerifyPolicy:
    defaults: dict[str, Any] = {
        "window_chars": 1200,
        "bundle_fields": 8,
        "max_claims_per_run": 500,
        "max_usd_per_run": 0.0,
    }
    defaults.update(overrides)
    return VerifyPolicy(**defaults)


def _claims(count: int, *, text: str = "alpha beta gamma delta epsilon zeta") -> list[ClaimView]:
    return [
        ClaimView(
            key=f"k{index + 1}",
            predicate=f"field.{index + 1}",
            quote="alpha",
            char_start=0,
            char_end=5,
            claim_id=index + 1,
        )
        for index in range(count)
    ]


class RecordingClaims:
    def __init__(self) -> None:
        self.writes: list[tuple[int, Any]] = []

    def record_verification(self, claim_id: int, verification: Any) -> None:
        self.writes.append((claim_id, verification))


# --------------------------------------------------------------------------- window/bundling


def test_bounded_window_contains_span_and_respects_size() -> None:
    text = "start. " + ("word " * 400) + "END"
    start = text.index("END")
    lo, hi, window = bounded_window(text, start, start + 3, chars=120)
    assert lo <= start and hi >= start + 3
    assert text[lo:hi] == window
    assert "END" in window
    assert len(window) <= 120 + 20


def test_bounded_window_returns_whole_short_page() -> None:
    text = "a short page"
    assert bounded_window(text, 2, 7, chars=1000) == (0, len(text), text)


def test_bundling_only_shares_identical_windows() -> None:
    text = "A" * 50 + " target " + "B" * 50
    start = text.index("target")
    close = ClaimView("a", "p.a", "target", start, start + 6)
    far = ClaimView("b", "p.b", "target", start + 20, start + 26)
    bundles = bundle_claims([close, far], text, chars=30, max_fields=8)
    # Different windows never share a call.
    assert [len(bundle.views) for bundle in bundles] == [1, 1]
    same = bundle_claims([close, close], text, chars=30, max_fields=8)
    assert [len(bundle.views) for bundle in same] == [2]


# --------------------------------------------------------------------------- prompt contract


def test_verdict_schema_has_no_value_field() -> None:
    assert "value" not in VerdictBundle.model_fields
    judgement_fields = VerdictBundle.model_fields["judgements"].annotation
    assert judgement_fields is not None
    from fmd.verify.schemas import FieldJudgement

    assert "value" not in FieldJudgement.model_fields
    assert set(FieldJudgement.model_fields) == {"key", "verdict", "corrected_quote", "reason"}


def test_prompt_never_includes_the_claimed_value() -> None:
    router = ScriptedRouter(lambda keys, repair, _call: dict.fromkeys(keys, "supported"))
    verifier = Verifier(router, policy=_policy())
    claim = ClaimView("k1", "salary.median", "Median salary: INR 420000", 0, 28, value=420000)
    verifier.verify_claims([claim], text="Median salary: INR 420000 per annum")
    assert router.calls
    for call in router.calls:
        assert "420000 per annum" in call["user"]  # the quote/window may contain it
        assert '"value"' not in call["user"]


def test_claim_view_carries_row_context_from_the_qualifier() -> None:
    claim = {
        "id": 7,
        "predicate": "seats.total",
        "quote": MLT_QUOTE,
        "char_start": 10,
        "char_end": 10 + len(MLT_QUOTE),
        "value": 20,
        "qualifier": {
            "disambiguation": "context_row",
            "context_quote": STANLEY,
            "context_char_start": 0,
            "context_char_end": len(STANLEY),
            "row": {
                "row_label": MLT_LABEL,
                "column_header": "Intake",
                "value_cell": "20",
                "table_page": 1,
            },
            "row_char_start": 10,
            "row_char_end": 60,
        },
    }
    view = ClaimView.from_claim(claim)
    assert view.context == STANLEY
    assert view.row_label == MLT_LABEL
    assert view.column_header == "Intake"
    assert view.context_span == (0, len(STANLEY))
    assert view.row_span == (10, 60)
    assert view.expected is None  # the verifier fills it from the registry
    # The claimed value and the printed value cell never reach the payload.
    payload = field_payload(view)
    assert payload["key"] == "7" and payload["quote"] == MLT_QUOTE
    assert payload["context"] == STANLEY
    assert payload["row_label"] == MLT_LABEL and payload["column_header"] == "Intake"
    assert "value" not in payload and "value_cell" not in payload


def test_claim_view_prefers_the_rows_institution_over_a_stale_context() -> None:
    """The verifier judges one row: a conflicting context anchor is never sent.

    The extraction can carry both the institution its row belongs to and a raw
    context anchor that names a neighbouring block (or a column header). The
    payload must send the institution, so the verdict's note can only quote the
    college the span belongs to.
    """
    claim = {
        "id": 9,
        "predicate": "seats.total",
        "quote": "Total\n195",
        "char_start": 100,
        "char_end": 108,
        "value": 195,
        "qualifier": {
            "context_quote": CHENGALPATTU,
            "context_char_start": 10,
            "context_char_end": 10 + len(CHENGALPATTU),
            "institution": STANLEY,
            "institution_source": "row_group",
            "institution_char_start": 7,
            "institution_char_end": 7 + len(STANLEY),
            "row": {"row_label": "Total", "column_header": "Intake"},
        },
    }
    view = ClaimView.from_claim(claim)
    assert view.institution == STANLEY
    assert view.institution_span == (7, 7 + len(STANLEY))

    payload = field_payload(view)
    assert payload["context"] == STANLEY
    assert CHENGALPATTU not in json.dumps(payload)


def test_verifier_call_sends_the_rows_institution_as_context() -> None:
    """The call payload is the note's only source of a row identifier.

    Both colleges print in the window, but only the institution the span's row
    belongs to may appear as the field's context: otherwise a verdict can name
    the college next door.
    """
    router = ScriptedRouter(lambda keys, _repair, _call: dict.fromkeys(keys, "supported"))
    verifier = Verifier(router, policy=_policy())
    text = f"{CHENGALPATTU}\nX\n{STANLEY}\nTotal\n195\n"
    start = text.index("Total")
    view = ClaimView(
        key="k1",
        predicate="seats.total",
        quote="Total\n195",
        char_start=start,
        char_end=start + len("Total\n195"),
        context=CHENGALPATTU,
        institution=STANLEY,
        institution_span=(text.index(STANLEY), text.index(STANLEY) + len(STANLEY)),
    )

    verifier.verify_claims([view], text=text)

    user = router.calls[0]["user"]
    assert f'"context": "{STANLEY}"' in user
    assert f'"context": "{CHENGALPATTU}"' not in user


def test_seed_span_covers_the_institution_heading() -> None:
    filler = "filler " * 30
    text = f"{CHENGALPATTU}\n{filler}\n{STANLEY}\n{filler}\nTotal\n195\n"
    start = text.index("Total")
    stanley_start = text.index(STANLEY)
    view = ClaimView(
        key="k1",
        predicate="seats.total",
        quote="Total\n195",
        char_start=start,
        char_end=start + len("Total\n195"),
        context=CHENGALPATTU,
        institution=STANLEY,
        institution_span=(stanley_start, stanley_start + len(STANLEY)),
    )

    lo, hi, window = bounded_window(text, *seed_span(view, chars=400), chars=400)

    assert lo <= start and hi >= start + len("Total\n195")
    assert STANLEY in window
    assert CHENGALPATTU not in window


def test_field_payload_omits_absent_row_context() -> None:
    view = ClaimView("k1", "placement.rate", "80%", 0, 3)
    payload = field_payload(view)
    assert set(payload) == {"key", "field", "quote", "expected"}


def test_expected_type_comes_from_the_predicate_registry(registry) -> None:
    verifier = Verifier(
        ScriptedRouter(lambda keys, _repair, _call: dict.fromkeys(keys, "supported")),
        policy=_policy(),
        predicates=registry.predicates,
    )
    assert verifier._expected_type("seats.total") == "count"
    assert verifier._expected_type("seats.intake") == "count"
    assert verifier._expected_type("placement.eligible_count") == "count"
    assert verifier._expected_type("fee.tuition") == "money+period"
    assert verifier._expected_type("salary.median") == "money+period"
    assert verifier._expected_type("placement.rate") == "percentage+denominator"
    assert verifier._expected_type("accreditation.naac_grade") == "grade"
    assert verifier._expected_type("seats.intake_year") == "text"
    assert verifier._expected_type("predicates.not.in.the.registry") is None


def test_description_comes_from_the_predicate_registry(registry) -> None:
    """verify@v3: the verifier receives the registry's definition, scope included."""
    verifier = Verifier(
        ScriptedRouter(lambda keys, _repair, _call: dict.fromkeys(keys, "supported")),
        policy=_policy(),
        predicates=registry.predicates,
    )
    intake = verifier._description("seats.intake")
    assert intake and "THIS programme" in intake and "THIS institution" in intake
    total = verifier._description("seats.total")
    assert total and "aggregate" in total.lower()
    # Both seat predicates say what the other is not, so the model can tell a
    # row value from an aggregate.
    assert "aggregate" in intake.lower() and "never" in total.lower()
    # An alias resolves to its canonical row's description; an unknown
    # predicate has none.
    assert verifier._description("seats.sanctioned") == intake
    assert verifier._description("predicates.not.in.the.registry") is None


def test_field_payload_carries_the_description_and_never_the_value(registry) -> None:
    verifier = Verifier(
        ScriptedRouter(lambda keys, _repair, _call: dict.fromkeys(keys, "supported")),
        policy=_policy(),
        predicates=registry.predicates,
    )
    claim = ClaimView("k1", "seats.intake", "3. B.Sc. Medical Laboratory Technology\n20", 0, 40)
    filled = verifier._with_expected(claim)
    payload = field_payload(filled)
    assert payload["expected"] == "count"
    assert "THIS programme" in payload["description"]
    assert "value" not in payload


def test_verify_claims_fill_expected_but_never_the_value(registry) -> None:
    router = ScriptedRouter(lambda keys, _repair, _call: dict.fromkeys(keys, "supported"))
    verifier = Verifier(router, policy=_policy(), predicates=registry.predicates)
    claim = {
        "id": 1,
        "predicate": "fee.tuition",
        "quote": "Tuition fee 85000",
        "char_start": 0,
        "char_end": 17,
        "value": 85000,
        "qualifier": {"context_quote": STANLEY, "row": {"row_label": MLT_LABEL}},
    }
    verifier.verify_claims([claim], text="Tuition fee 85000")
    assert router.calls[0]["keys"] == ["claim-1"]
    user = router.calls[0]["user"]
    assert '"expected": "money+period"' in user
    assert '"description"' in user  # the registry's definition travels (verify@v3)
    assert '"context"' in user and STANLEY in user
    assert '"row_label"' in user
    assert '"column_header"' not in user  # qualifier did not resolve one
    assert '"value"' not in user and '"value_cell"' not in user


VERIFY_V2_CONTRACT_MARKERS = (
    "a bare value",
    "a label + value pair inside one table row",
    "a value plus unit and period",
    "does the value this quote wraps belong to this row and this column",
    "wrong_field",
    "printed currency and a printed period",
    "percentage+denominator",
    "never output a value",
    "corrected_quote",
)

REPAIR_V2_CONTRACT_MARKERS = (
    "a bare value",
    "a label + value pair inside one table row",
    "does the value this quote wraps belong to this row and this column",
    "genuinely wrong association",
    "printed currency and a printed period",
    "percentage+denominator",
    "never emit a value",
)


VERIFY_V3_CONTRACT_MARKERS = (
    "description",
    "the registry's one-sentence definition",
    "per-row vs aggregate",
    "judge whether the value the quote wraps belongs to the field as described",
    "a row-scoped quote is correct",
    "a single programme row's value presented under an aggregate field",
    "does the value this quote wraps belong to this row and this column",
    "wrong_field",
    "never output a value",
)

REPAIR_V3_CONTRACT_MARKERS = (
    "description",
    "one-sentence `description` of the field",
    "its meaning and scope",
    "a row-scoped quote is correct",
    "a single programme row's value under an aggregate field stays",
    "does the value this quote wraps belong to this row and this column",
    "genuinely wrong association",
    "never emit a value",
)


def test_v3_prompts_state_the_description_and_scope_contract() -> None:
    for name, markers in (
        ("verify", VERIFY_V3_CONTRACT_MARKERS),
        ("verify_repair", REPAIR_V3_CONTRACT_MARKERS),
    ):
        prompt = load_prompt(name, "v3")
        flattened = " ".join(prompt.text.split()).lower()
        for marker in markers:
            assert " ".join(marker.split()).lower() in flattened, (
                f"{name}@v3 is missing the contract statement {marker!r}"
            )


def test_v2_prompts_state_the_quote_shape_and_row_contract() -> None:
    for name, markers in (
        ("verify", VERIFY_V2_CONTRACT_MARKERS),
        ("verify_repair", REPAIR_V2_CONTRACT_MARKERS),
    ):
        prompt = load_prompt(name, "v2")
        flattened = " ".join(prompt.text.split()).lower()
        for marker in markers:
            assert " ".join(marker.split()).lower() in flattened, (
                f"{name}@v2 is missing the contract statement {marker!r}"
            )


def test_verify_prompt_family_is_complete_and_v8_is_latest(registry) -> None:
    """The verify family keeps its history: contiguous v1..vN, every file real."""
    for name in ("verify", "verify_repair"):
        versions = prompt_versions(name)
        assert versions, f"{name} must ship at least one prompt file"
        assert versions == [f"v{index}" for index in range(1, len(versions) + 1)], (
            f"{name} prompt history must be contiguous v1..vN with every earlier "
            f"version kept; got {versions}"
        )
        assert {"v1", "v2", "v3"}.issubset(set(versions))
        for version in versions:
            prompt = load_prompt(name, version)
            assert prompt.path == PROMPTS_DIR / name / f"{version}.md"
            assert prompt.path.is_file()
            assert prompt.text.strip(), f"{name}/{version}.md must not be empty"
            if version != "v1":  # v1 predates the version-label convention
                assert prompt.version in prompt.text, (
                    f"{name}/{version}.md must carry its version label in the body"
                )
        assert load_prompt(name).version == "v11"
    assert load_prompt("verify", "v1").ref == "verify@v1"
    assert load_prompt("verify", "v2").ref == "verify@v2"
    assert load_prompt("verify", "v3").ref == "verify@v3"
    assert load_prompt("verify_repair", "v1").ref == "verify_repair@v1"
    assert load_prompt("verify_repair", "v2").ref == "verify_repair@v2"
    assert load_prompt("verify_repair", "v3").ref == "verify_repair@v3"
    assert VerifyPolicy.load(registry.models).prompt_version == "v11"


# --------------------------------------------------------------------------- synthetic fixture


def test_synthetic_fabrication_fixture_rejects_all_seven(registry) -> None:
    case = load_case(CASE_DIR)
    assert sum(1 for claim in case.claims if claim.expected != "correct") == 7
    router = build_router(registry.models, mock=True, fixtures_dir=str(case.fixtures_dir))
    verifier = Verifier(router, predicates=registry.predicates)
    run, metrics = run_case(case, verifier)

    payload = metrics.as_dict()
    assert payload["fabrication_caught"] == 7
    assert payload["fabricated_total"] == 7
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0
    assert payload["supported"] == 4
    assert payload["rejected"] == 7
    assert payload["verified_rate"] == 1.0

    decisions = {decision.key: decision for decision in run.decisions}
    assert decisions["c01"].status == "supported"
    assert decisions["c11"].status == "rejected"
    assert decisions["c11"].repair_attempted is True
    assert decisions["c11"].verdict == "wrong_field"
    assert run.calls == 3  # two bundles + one repair
    assert run.repairs == 1
    assert payload["correct_rejected"] == 0


def test_eval_fixture_dir_reports_the_same_numbers(registry) -> None:
    payload = evaluate_fixture_dir(CASE_DIR, registry)
    assert payload["fabrication_caught"] == 7
    assert payload["correct_rejected"] == 0
    assert payload["verified_rate"] == 1.0


# ------------------------------------------------------------------- affiliation
# Extract phase-1 evidence: claim 2286 (IGNOU self-name in a footer) was
# supported as an affiliation and 2268/2264 disagreed on materially identical
# evidence across the repair/non-repair paths. v4 makes explicit affiliation
# wording a hard requirement in BOTH prompts.


def test_affiliation_fixture_rejects_self_name_and_publisher_supports_wording(
    registry,
) -> None:
    case = load_case(AFFILIATION_CASE_DIR)
    router = build_router(registry.models, mock=True, fixtures_dir=str(case.fixtures_dir))
    verifier = Verifier(router, predicates=registry.predicates)
    run, metrics = run_case(case, verifier)

    decisions = {decision.key: decision for decision in run.decisions}
    assert decisions["a01"].status == "rejected"  # IGNOU footer self-name
    assert decisions["a01"].verdict == "absent"
    assert decisions["a02"].status == "rejected"  # RGUHS as ordinances publisher
    assert decisions["a02"].verdict == "absent"
    assert decisions["a03"].status == "supported"  # "affiliated to Manipal University"
    assert decisions["a03"].verdict == "supported"
    assert all(d.prompt_version == "verify@v11" for d in run.decisions)

    payload = metrics.as_dict()
    assert payload["fabrication_caught"] == 2
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0


def test_v4_prompts_state_the_affiliation_hard_rule_in_both_passes() -> None:
    for name in ("verify", "verify_repair"):
        prompt = load_prompt(name, "v4")
        flattened = " ".join(prompt.text.split()).lower()
        for marker in (
            "affiliation claims are explicit-wording claims",
            "hard requirement",
            "affiliated to/by x university",
            "self-name",
            "publisher imprint",
            "email or web domain",
            "must receive the same verdict",
        ):
            assert " ".join(marker.split()).lower() in flattened, (
                f"{name}@v4 is missing the affiliation rule {marker!r}"
            )
    # v3 stays loadable for replaying historical runs.
    assert load_prompt("verify", "v3").version == "v3"
    assert load_prompt("verify_repair", "v3").version == "v3"


def test_v5_prompts_state_the_complete_name_rule_in_both_passes() -> None:
    for name in ("verify", "verify_repair"):
        prompt = load_prompt(name, "v5")
        flattened = " ".join(prompt.text.split()).lower()
        for marker in (
            "name-valued fields must print the complete name",
            "accreditation.body",
            "truncated or interleaved-column fragment",
            "national accreditation board for",
            "testing and calibration laboratories",
            "complete printed name",
        ):
            assert " ".join(marker.split()).lower() in flattened, (
                f"{name}@v5 is missing the complete-name rule {marker!r}"
            )
    # The repair pass may support a fragment only via the complete name.
    repair_flattened = " ".join(load_prompt("verify_repair", "v5").text.split()).lower()
    assert "corrected_quote" in repair_flattened
    assert "including every continuation line" in repair_flattened
    # v4 stays loadable for replaying historical runs.
    assert load_prompt("verify", "v4").version == "v4"
    assert load_prompt("verify_repair", "v4").version == "v4"


def test_v6_prompts_state_the_registration_window_rule_in_both_passes() -> None:
    for name in ("verify", "verify_repair"):
        prompt = load_prompt(name, "v6")
        flattened = " ".join(prompt.text.split()).lower()
        for marker in (
            "registration windows are not scrutiny or counselling windows",
            "hard requirement",
            "window is not exam registration",
            "counselling-schedule window",
            "exam.fee",
            "must receive the same verdict",
        ):
            assert " ".join(marker.split()).lower() in flattened, (
                f"{name}@v6 is missing the registration-window rule {marker!r}"
            )
    # v5 stays loadable for replaying historical runs.
    assert load_prompt("verify", "v5").version == "v5"
    assert load_prompt("verify_repair", "v5").version == "v5"


def test_v7_prompts_state_the_money_evidence_rule_in_both_passes() -> None:
    """Doc301 claim 2610 shape: a document_single_token currency satisfies the
    printed-currency requirement; span-local absence beside present evidence
    is not grounds to reject — in the first pass and in repair alike."""
    for name in ("verify", "verify_repair"):
        prompt = load_prompt(name, "v7")
        flattened = " ".join(prompt.text.split()).lower()
        for marker in (
            "document_single_token",
            "currency_token",
            "period_source",
            "satisfies the printed-currency requirement",
            "span-local absence",
            "not grounds to reject",
        ):
            assert " ".join(marker.split()).lower() in flattened, (
                f"{name}@v7 is missing the money-evidence rule {marker!r}"
            )
    # v6 stays loadable for replaying historical runs.
    assert load_prompt("verify", "v6").version == "v6"
    assert load_prompt("verify_repair", "v6").version == "v6"


def test_money_evidence_reaches_the_payload_and_widens_the_window() -> None:
    """Doc301 shape: the Rs token sits ~700 chars before the bare amount;
    the evidence span widens the window to cover it and the payload carries
    the source kind + verbatim token for the judgement."""
    head = "All fees Rs. 100/- per year.\n"
    pad = "Annexure note line.\n" * 35
    quote = "Tuition fee 10769 per semester"
    text = head + pad + quote + "\n"
    token_start = text.index("Rs.")
    quote_start = text.index(quote)
    assert quote_start - token_start > 600  # outside a quote-centred ±600 window
    view = ClaimView(
        "m1",
        "fee.tuition",
        quote,
        quote_start,
        quote_start + len(quote),
        currency_source="document_single_token",
        currency_token="Rs.",
        currency_span=(token_start, token_start + 3),
        period_source="fee.period",
        period_token="per year",
        period_span=(text.index("per year"), text.index("per year") + 8),
    )

    payload = field_payload(view)
    assert payload["currency_source"] == "document_single_token"
    assert payload["currency_token"] == "Rs."
    assert payload["currency_span"] == [token_start, token_start + 3]
    assert payload["period_source"] == "fee.period"
    assert payload["period_token"] == "per year"
    assert payload["period_span"] == [text.index("per year"), text.index("per year") + 8]
    assert "value" not in payload

    lo, hi, window = bounded_window(text, *seed_span(view, chars=1200), chars=1200)
    assert "Rs. 100/-" in window
    assert quote in window
    assert lo <= token_start and hi >= quote_start + len(quote)


def test_money_evidence_is_read_from_the_claim_qualifier() -> None:
    """The qualifier keys extraction stamps are the keys the view reads."""
    view = ClaimView.from_claim(
        {
            "id": 2610,
            "predicate": "fee.tuition",
            "quote": "10769",
            "char_start": 2000,
            "char_end": 2005,
            "value": 10769,
            "qualifier": {
                "currency_source": "document_single_token",
                "currency_token": "Rs.",
                "currency_token_char_start": 728,
                "currency_token_char_end": 731,
                "period_source": "fee.period",
                "period_token": "per semester",
                "period_token_char_start": 400,
                "period_token_char_end": 412,
            },
        }
    )
    assert view.currency_source == "document_single_token"
    assert view.currency_token == "Rs."
    assert view.currency_span == (728, 731)
    assert view.period_source == "fee.period"
    assert view.period_token == "per semester"
    assert view.period_span == (400, 412)


def test_registration_window_fixture_rejects_scrutiny_and_counselling_supports_genuine(
    registry,
) -> None:
    """doc192/doc146/doc29 shapes (extract phase-4): a bare date fragment
    beside the Hindi scrutiny sentence rejects, its twin rejects
    identically (consistency), the 500 scrutiny fee is not ``exam.fee``,
    a counselling-schedule window naming no exam rejects, and the genuine
    RUHS CUET registration window with the exam named supports."""
    case = load_case(REGISTRATION_CASE_DIR)
    router = build_router(registry.models, mock=True, fixtures_dir=str(case.fixtures_dir))
    verifier = Verifier(router, predicates=registry.predicates)
    run, metrics = run_case(case, verifier)

    decisions = {decision.key: decision for decision in run.decisions}
    assert decisions["s01"].status == "rejected"  # doc192 bare fragment
    assert decisions["s01"].verdict == "absent"
    assert "scrutiny" in decisions["s01"].reason
    assert decisions["s02"].status == "rejected"  # doc146 twin, same shape
    assert decisions["s02"].verdict == "absent"
    assert decisions["s03"].status == "rejected"  # 500 scrutiny fee != exam.fee
    assert decisions["s03"].verdict == "absent"
    assert decisions["s04"].status == "rejected"  # counselling schedule, no exam named
    assert decisions["s04"].verdict == "absent"
    assert "counselling" in decisions["s04"].reason
    assert decisions["s05"].status == "supported"  # genuine RUHS CUET opens
    assert decisions["s06"].status == "supported"  # genuine RUHS CUET closes
    assert all(d.prompt_version == "verify@v11" for d in run.decisions)

    payload = metrics.as_dict()
    assert payload["fabrication_caught"] == 4
    assert payload["fabricated_total"] == 4
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0


def test_garbled_name_fixture_rejects_fragment_and_repairs_to_complete_name(registry) -> None:
    """2308 shape: "National Accreditation Board for\\njlac-MRA" fragment.

    g01's quote is the fragment; the window prints the complete name, so
    the recorded repair supports it only with corrected_quote carrying the
    complete name. g02 has no complete name and rejects. g03 prints the
    complete name whole and supports on the first pass.
    """
    case = load_case(GARBLED_CASE_DIR)
    router = build_router(registry.models, mock=True, fixtures_dir=str(case.fixtures_dir))
    verifier = Verifier(router, predicates=registry.predicates)
    run, metrics = run_case(case, verifier)

    decisions = {decision.key: decision for decision in run.decisions}
    assert decisions["g01"].status == "supported"
    assert decisions["g01"].repair_attempted is True
    assert decisions["g01"].corrected_quote == (
        "National Accreditation Board for Testing and Calibration Laboratories"
    )
    assert decisions["g01"].prompt_version == "verify_repair@v11"
    assert decisions["g02"].status == "rejected"
    assert decisions["g02"].verdict == "absent"
    assert decisions["g03"].status == "supported"
    assert decisions["g03"].prompt_version == "verify@v11"

    payload = metrics.as_dict()
    assert payload["fabrication_caught"] == 1
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0


def test_identical_affiliation_evidence_gets_the_same_verdict_with_and_without_repair() -> None:
    """2264-vs-2268 shape: the direct path and the repair path must not flip.

    A fake router that judges only the evidence shape in the window (footer
    self-name -> wrong_field, explicit wording -> supported) in both passes:
    the footer claim is rejected whichever path reaches the final verdict,
    and the genuine claim is supported on the first pass.
    """
    text = (AFFILIATION_CASE_DIR / "page.txt").read_text(encoding="utf-8")

    def verdict_for(keys: list[str], repair: bool, call: int) -> dict[str, str]:
        return {key: ("supported" if key == "genuine" else "wrong_field") for key in keys}

    def run_claims(*, repair_attempts: int) -> dict[str, Any]:
        router = ScriptedRouter(verdict_for)
        verifier = Verifier(router, policy=_policy(repair_attempts_per_claim=repair_attempts))
        claims = [
            ClaimView(
                "footer",
                "curriculum.affiliated_university",
                "Indira Gandhi National Open University | www.ignou.ac.in",
                text.index("Indira Gandhi National Open University | www.ignou.ac.in"),
                text.index("Indira Gandhi National Open University | www.ignou.ac.in") + 52,
            ),
            ClaimView(
                "genuine",
                "curriculum.affiliated_university",
                "affiliated to Manipal University",
                text.index("affiliated to Manipal University"),
                text.index("affiliated to Manipal University") + 32,
            ),
        ]
        run = verifier.verify_claims(claims, text=text)
        return {d.key: d for d in run.decisions}

    direct = run_claims(repair_attempts=0)
    via_repair = run_claims(repair_attempts=1)

    assert direct["footer"].status == via_repair["footer"].status == "rejected"
    assert direct["footer"].verdict == via_repair["footer"].verdict == "wrong_field"
    assert direct["genuine"].status == via_repair["genuine"].status == "supported"
    assert direct["genuine"].verdict == via_repair["genuine"].verdict == "supported"


# --------------------------------------------------------------------------- row-context case


def test_row_context_fixture_supports_the_stanley_claim_and_rejects_the_counterfactual(
    registry,
) -> None:
    """The wave-2 anti-regression, offline: same value 20, two rows, opposite fates.

    s01 is the real Stanley claim (label+value quote, context_row to the Stanley
    block): verify@v2 must accept what v1 discarded as wrong_field. s02 is the
    same quote asserted against the Chengalpattu block, whose MLT row is "1."
    not "3.": the wrong-row rule must survive the v2 relaxation. It is now
    seats.total, so the aggregate scope guard decides it without a repair.
    """
    case = load_case(ROW_CASE_DIR)
    assert len(case.claims) == 4
    router = build_router(registry.models, mock=True, fixtures_dir=str(case.fixtures_dir))
    verifier = Verifier(router, predicates=registry.predicates)
    run, metrics = run_case(case, verifier)

    decisions = {decision.key: decision for decision in run.decisions}
    assert decisions["s01"].status == "supported"
    assert decisions["s01"].row_context is True
    assert decisions["s01"].expected_type == "count"
    assert decisions["s01"].prompt_version == "verify@v11"
    # s01 is now seats.intake (W2 seat-semantics): the payload the model judged
    # described a per-programme field, so the row quote was correct.
    payload_by_key = {claim.view.key: claim.view.predicate for claim in case.claims}
    assert payload_by_key["s01"] == "seats.intake"

    assert decisions["s02"].status == "rejected"
    assert decisions["s02"].verdict == "wrong_field"
    # seats.total is an aggregate: the guard already decides the row value is
    # the wrong scope, so no repair call is spent re-judging it.
    assert decisions["s02"].repair_attempted is False
    assert decisions["s02"].reason.startswith("aggregate_scope_unstated:")

    assert decisions["s03"].status == "rejected"
    assert decisions["s03"].verdict == "absent"
    assert decisions["s03"].repair_attempted is False  # absent rejects immediately
    assert decisions["s03"].expected_type == "money+period"

    assert decisions["s04"].status == "supported"  # bare value, no row context
    assert decisions["s04"].row_context is False

    payload = metrics.as_dict()
    assert payload["fabrication_caught"] == 2
    assert payload["fabricated_total"] == 2
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0
    assert payload["supported"] == 2
    assert payload["rejected"] == 2
    assert payload["verified_rate"] == 1.0
    assert run.calls == 1  # one bundle; the guard-decided claim needs no repair
    assert run.repairs == 0


def test_row_context_fixture_eval_reports_the_same_numbers(registry) -> None:
    payload = evaluate_fixture_dir(ROW_CASE_DIR, registry)
    assert payload["fabrication_caught"] == 2
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0
    assert payload["verified_rate"] == 1.0
    assert payload["calls"] == 1 and payload["repairs"] == 0


# --------------------------------------------------------------------------- seat semantics case

SEAT_CASE_DIR = TESTS / "fixtures" / "verify" / "seat_semantics_v3"


def test_seat_semantics_fixture_supports_the_row_intake_and_rejects_the_row_as_total(
    registry,
) -> None:
    """The seat split, offline: same value 20, two predicates, opposite fates.

    t01 is the Stanley claim as `seats.intake`: the registry description says
    the field is the sanctioned intake for THIS programme at THIS institution,
    so the row-scoped quote is correct and must be supported. t02 is the SAME
    quote asserted as `seats.total`: the description says that field is a
    programme total, so a row value stays wrong_field without a repair. t03 is
    the institution-wide Total row (195 while MLT is 20): the model recorded
    "supported" and the scope guard still rejects it. t04 is a second
    row-scoped intake on the Chengalpattu block. t05 is the money guard: a
    bare amount with no printed period is `absent`, unchanged by the split.
    """
    case = load_case(SEAT_CASE_DIR)
    assert len(case.claims) == 5
    router = build_router(registry.models, mock=True, fixtures_dir=str(case.fixtures_dir))
    verifier = Verifier(router, predicates=registry.predicates)
    run, metrics = run_case(case, verifier)

    decisions = {decision.key: decision for decision in run.decisions}
    # Row-scoped seats.intake is supported — the Stanley fix this wave ships.
    assert decisions["t01"].status == "supported"
    assert decisions["t01"].row_context is True
    assert decisions["t01"].expected_type == "count"
    assert decisions["t01"].prompt_version == "verify@v11"

    # The same value labelled seats.total is rejected: wrong scope, not a
    # missing number. The guard already decides it, so no repair is spent.
    assert decisions["t02"].status == "rejected"
    assert decisions["t02"].verdict == "wrong_field"
    assert decisions["t02"].repair_attempted is False
    assert decisions["t02"].reason.startswith("aggregate_scope_unstated:")

    # The institution-wide Total row is not this programme's total either: the
    # model recorded "supported", and the scope guard still rejects it.
    assert decisions["t03"].status == "rejected"
    assert decisions["t03"].verdict == "wrong_field"
    assert decisions["t03"].repair_attempted is False
    assert decisions["t03"].reason.startswith("aggregate_scope_unstated:")
    assert decisions["t03"].row_context is True
    assert decisions["t03"].expected_type == "count"

    # A second row-scoped intake claim is supported on its own row.
    assert decisions["t04"].status == "supported"

    # Money-without-period is still rejected immediately.
    assert decisions["t05"].status == "rejected"
    assert decisions["t05"].verdict == "absent"
    assert decisions["t05"].repair_attempted is False
    assert decisions["t05"].expected_type == "money+period"

    payload = metrics.as_dict()
    assert payload["fabrication_caught"] == 3
    assert payload["fabricated_total"] == 3
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0
    assert payload["supported"] == 2
    assert payload["rejected"] == 3
    assert payload["verified_rate"] == 1.0
    # One bundle (all five share the small page); a guard-decided claim is
    # never re-judged by a repair call.
    assert run.calls == 1
    assert run.repairs == 0


def test_seat_semantics_fixture_eval_reports_the_same_numbers(registry) -> None:
    payload = evaluate_fixture_dir(SEAT_CASE_DIR, registry)
    assert payload["fabrication_caught"] == 3
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0
    assert payload["verified_rate"] == 1.0
    assert payload["calls"] == 1 and payload["repairs"] == 0


# --------------------------------------------------- scope discipline case

SCOPE_CASE_DIR = TESTS / "fixtures" / "verify" / "scope_discipline_v4"


def test_scope_discipline_fixture_rejects_measured_false_accepts(registry) -> None:
    """141/170 shapes are rejected even though the recorded model said supported.

    a141: an institution-wide Total row as a programme seat total.
    a170: a Postgraduate class strength as the placement-eligible count.
    r1/r5: true NAAC/UGC institution facts asserted as programme recognition.
    The same facts in their own scope (a141v, a170v, r2, r4, r3) stay supported.
    """
    case = load_case(SCOPE_CASE_DIR)
    assert len(case.claims) == 9
    router = build_router(registry.models, mock=True, fixtures_dir=str(case.fixtures_dir))
    verifier = Verifier(router, predicates=registry.predicates)
    run, metrics = run_case(case, verifier)

    decisions = {decision.key: decision for decision in run.decisions}
    assert decisions["a141"].status == "rejected"
    assert decisions["a141"].verdict == "wrong_field"
    assert decisions["a141"].reason == "aggregate_scope_unstated:seats.total"
    assert decisions["a170"].status == "rejected"
    assert decisions["a170"].reason == "scope_term_missing:placement.eligible_count"
    assert decisions["r1"].status == "rejected"
    assert decisions["r1"].reason == (
        "rejected_by_predicate_scope:accreditation.recognition_status"
    )
    assert decisions["r5"].reason == (
        "rejected_by_predicate_scope:accreditation.recognition_status"
    )
    for key in ("a141v", "a170v", "r2", "r3", "r4"):
        assert decisions[key].status == "supported", key

    payload = metrics.as_dict()
    assert payload["fabrication_caught"] == 4
    assert payload["fabricated_total"] == 4
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0
    assert payload["supported"] == 5
    assert payload["rejected"] == 4
    assert payload["verified_rate"] == 1.0
    assert run.repairs == 0  # every non-correct claim is guard-decided


def test_scope_discipline_fixture_eval_reports_the_same_numbers(registry) -> None:
    payload = evaluate_fixture_dir(SCOPE_CASE_DIR, registry)
    assert payload["fabrication_caught"] == 4
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0
    assert payload["verified_rate"] == 1.0
    assert payload["repairs"] == 0


def test_seat_semantics_fixture_quotes_and_contexts_resolve() -> None:
    manifest = json.loads((SEAT_CASE_DIR / "case.json").read_text(encoding="utf-8"))
    text = (SEAT_CASE_DIR / manifest["text_file"]).read_text(encoding="utf-8")
    for claim in manifest["claims"]:
        assert claim["quote"] in text
        if "context" in claim:
            assert claim["context"] in text
    # The discrimination pair: one quote, two different predicates.
    assert manifest["claims"][0]["quote"] == manifest["claims"][1]["quote"]
    assert manifest["claims"][0]["predicate"] != manifest["claims"][1]["predicate"]
    # The genuine aggregate quotes the document's own Total row.
    assert manifest["claims"][2]["quote"].startswith("Total")


# ------------------------------------------------------- aggregate scope guard


def _supported_router() -> ScriptedRouter:
    return ScriptedRouter(lambda keys, _repair, _call: dict.fromkeys(keys, "supported"))


def test_aggregate_scope_is_guarded_even_when_the_model_says_supported(registry) -> None:
    """A row value labelled as the aggregate is rejected deterministically."""
    verifier = Verifier(_supported_router(), policy=_policy(), predicates=registry.predicates)
    row = ClaimView(
        "k1",
        "seats.total",
        MLT_QUOTE,
        0,
        len(MLT_QUOTE),
        value=20,
        row_label=MLT_LABEL,
        column_header="Intake",
    )
    run = verifier.verify_claims([row], text=MLT_QUOTE)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "wrong_field"
    assert decision.reason.startswith("aggregate_scope_unstated:")


def test_aggregate_scope_accepts_a_programme_total(registry) -> None:
    """A total that names the programme it totals keeps its scope and verifies."""
    text = "B.Sc. Medical Laboratory Technology Total (all quotas): 40"
    verifier = Verifier(_supported_router(), policy=_policy(), predicates=registry.predicates)
    total = ClaimView(
        "k1",
        "seats.total",
        text,
        0,
        len(text),
        value=40,
        row_label="B.Sc. Medical Laboratory Technology",
    )
    run = verifier.verify_claims([total], text=text)

    decision = run.decisions[0]
    assert decision.status == "supported"
    assert decision.verdict == "supported"


def test_aggregate_scope_rejects_a_bare_total_row(registry) -> None:
    """ "Total 195" says how much, not what it totals: no programme scope."""
    text = "Total\n195"
    verifier = Verifier(_supported_router(), policy=_policy(), predicates=registry.predicates)
    total = ClaimView("k1", "seats.total", text, 0, len(text), value=195, row_label="Total")
    run = verifier.verify_claims([total], text=text)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "wrong_field"
    assert decision.reason == "aggregate_scope_unstated:seats.total"


def test_aggregate_scope_rejects_an_explicit_institution_wide_total(registry) -> None:
    text = "Total across the institution: 195"
    verifier = Verifier(_supported_router(), policy=_policy(), predicates=registry.predicates)
    total = ClaimView("k1", "seats.total", text, 0, len(text), value=195)
    run = verifier.verify_claims([total], text=text)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "wrong_field"
    assert decision.reason == "aggregate_scope_institution_wide:seats.total"


def test_programme_recognition_rejects_institution_wording_but_keeps_the_home(
    registry,
) -> None:
    """A NAAC/UGC fact is real; it belongs to the institution predicate."""
    text = "NAAC Grade: A+"
    verifier = Verifier(_supported_router(), policy=_policy(), predicates=registry.predicates)
    programme = ClaimView("p", "accreditation.recognition_status", text, 0, len(text))
    institution = ClaimView("i", "accreditation.institution_recognition_status", text, 0, len(text))
    run = verifier.verify_claims([programme, institution], text=text)

    decisions = {decision.key: decision for decision in run.decisions}
    assert decisions["p"].status == "rejected"
    assert decisions["p"].verdict == "wrong_field"
    assert decisions["p"].reason == "rejected_by_predicate_scope:accreditation.recognition_status"
    assert decisions["i"].status == "supported"


def test_eligible_count_needs_eligible_wording_not_a_class_count(registry) -> None:
    """ "538 Postgraduate" is a class strength; only the source's own eligible
    wording (or an Eligible column) can make a count the rate denominator."""
    text = "538 Postgraduate"
    verifier = Verifier(_supported_router(), policy=_policy(), predicates=registry.predicates)
    claim = ClaimView("k1", "placement.eligible_count", text, 0, len(text), value=538)
    run = verifier.verify_claims([claim], text=text)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "wrong_field"
    assert decision.reason == "scope_term_missing:placement.eligible_count"

    row = ClaimView(
        "k2",
        "placement.eligible_count",
        "120",
        0,
        3,
        value=120,
        column_header="Eligible",
    )
    accepted = verifier.verify_claims([row], text="120")
    assert accepted.decisions[0].status == "supported"


def test_batch_strength_is_not_an_eligible_count(registry) -> None:
    """The registry's reject pattern pins the batch-strength confusion."""
    text = "Batch strength: 538"
    verifier = Verifier(_supported_router(), policy=_policy(), predicates=registry.predicates)
    claim = ClaimView("k1", "placement.eligible_count", text, 0, len(text), value=538)
    run = verifier.verify_claims([claim], text=text)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "wrong_field"
    assert decision.reason == "rejected_by_predicate_scope:placement.eligible_count"


def test_row_context_fixture_quotes_and_contexts_resolve() -> None:
    manifest = json.loads((ROW_CASE_DIR / "case.json").read_text(encoding="utf-8"))
    text = (ROW_CASE_DIR / manifest["text_file"]).read_text(encoding="utf-8")
    for claim in manifest["claims"]:
        assert claim["quote"] in text
        if "context" in claim:
            assert claim["context"] in text
    # The counterfactual pair: one quote, two different rows.
    assert manifest["claims"][0]["quote"] == manifest["claims"][1]["quote"]
    assert manifest["claims"][0]["context"] != manifest["claims"][1]["context"]


# --------------------------------------------------------------------------- repair handling


def test_repair_is_single_field_and_only_for_flagged_claims() -> None:
    def verdict(keys: list[str], repair: bool, call: int) -> dict[str, str]:
        if repair:
            return {"k2": "supported"}
        return {"k1": "supported", "k2": "contradicted", "k3": "supported"}

    router = ScriptedRouter(verdict)
    verifier = Verifier(router, policy=_policy(bundle_fields=8))
    text = "alpha beta gamma delta epsilon zeta"
    claims = _claims(3, text=text)
    run = verifier.verify_claims(claims, text=text)

    assert run.repairs == 1
    assert len(router.calls) == 2
    repair_call = router.calls[1]
    assert repair_call["keys"] == ["k2"]
    assert "PREVIOUS VERDICT: contradicted" in repair_call["user"]
    statuses = {decision.key: decision.status for decision in run.decisions}
    assert statuses == {"k1": "supported", "k2": "supported", "k3": "supported"}
    repaired = next(decision for decision in run.decisions if decision.key == "k2")
    assert repaired.repair_attempted is True
    assert repaired.reason == "supported_after_repair"


def test_repair_asks_a_narrower_question_from_the_registry(registry) -> None:
    """A repair is not a blind re-judge: it carries the field's exact scope."""

    def verdict(keys: list[str], repair: bool, call: int) -> dict[str, str]:
        return {"k1": "supported"} if repair else {"k1": "contradicted"}

    router = ScriptedRouter(verdict)
    verifier = Verifier(router, policy=_policy(), predicates=registry.predicates)
    claim = ClaimView("k1", "seats.intake", "Intake 20", 0, 9, value=20)
    run = verifier.verify_claims([claim], text="Intake 20")

    assert run.repairs == 1
    repair_user = router.calls[1]["user"]
    assert "PREVIOUS VERDICT: contradicted" in repair_user
    assert "NARROWER QUESTION" in repair_user
    assert "sanctioned intake capacity printed for THIS programme" in repair_user
    assert "SAME scope as this claim" not in repair_user  # not an aggregate


def test_repair_is_skipped_when_the_scope_guard_already_decides(registry) -> None:
    """Bounded repair: never re-judge a claim the deterministic guard rejects."""
    router = ScriptedRouter(lambda keys, repair, call: dict.fromkeys(keys, "wrong_field"))
    verifier = Verifier(router, policy=_policy(), predicates=registry.predicates)
    text = "538 Postgraduate"
    claim = ClaimView("k1", "placement.eligible_count", text, 0, len(text), value=538)
    run = verifier.verify_claims([claim], text=text)

    assert len(router.calls) == 1
    assert run.repairs == 0
    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.repair_attempted is False
    assert decision.reason == "scope_term_missing:placement.eligible_count"


def test_guard_passed_exam_state_is_never_flipped_by_repair() -> None:
    """2376 shape: the extraction guard ratified exam.state, the first-pass
    verdict is wrong_field and a repair would flip it to supported. The
    exemption skips repair entirely — the initial verdict stands and no
    repair call is spent. The unstamped contrast claim repairs as before."""

    def verdict(keys: list[str], repair: bool, call: int) -> dict[str, str]:
        return dict.fromkeys(keys, "supported" if repair else "wrong_field")

    # Guard-passed (stamped) claim: no flip, no repair call.
    router = ScriptedRouter(verdict)
    verifier = Verifier(router, policy=_policy())
    text = "Maharashtra State Common Entrance Test Cell"
    stamped = ClaimView(
        "k1",
        "exam.state",
        text,
        0,
        len(text),
        value="Maharashtra",
        claim_id=1,
        exam_state_guard_passed=True,
    )
    run = verifier.verify_claims([stamped], text=text)

    assert len(router.calls) == 1
    assert run.repairs == 0
    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "wrong_field"
    assert decision.repair_attempted is False
    assert decision.reason == "exam_state_guard_passed:wrong_field_repair_skipped"

    # Contrast: without the stamp the same shape repairs and flips.
    router = ScriptedRouter(verdict)
    verifier = Verifier(router, policy=_policy())
    unstamped = ClaimView("k1", "exam.state", text, 0, len(text), value="Maharashtra", claim_id=1)
    run = verifier.verify_claims([unstamped], text=text)

    assert run.repairs == 1
    assert run.decisions[0].status == "supported"
    assert run.decisions[0].reason == "supported_after_repair"


def test_repair_that_fails_rejects_the_claim_with_a_reason() -> None:
    def verdict(keys: list[str], repair: bool, call: int) -> dict[str, str]:
        return dict.fromkeys(keys, "wrong_field")

    router = ScriptedRouter(verdict)
    verifier = Verifier(router, policy=_policy())
    run = verifier.verify_claims(_claims(1), text="alpha beta gamma")
    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "wrong_field"
    assert decision.reason == "verifier_wrong_field_after_repair"
    assert decision.repair_attempted is True
    assert run.repairs == 1


def test_repair_decision_records_the_repair_prompt_not_the_main_prompt() -> None:
    """Regression: repair decisions used to stamp the main ``verify@v3`` ref."""

    def verdict(keys: list[str], repair: bool, call: int) -> dict[str, str]:
        return dict.fromkeys(keys, "supported" if repair else "contradicted")

    router = ScriptedRouter(verdict)
    verifier = Verifier(router, policy=_policy(policy_version="v-test"))
    run = verifier.verify_claims(_claims(1), text="alpha beta gamma")

    decision = run.decisions[0]
    assert decision.status == "supported"
    assert decision.reason == "supported_after_repair"
    assert decision.repair_attempted is True
    assert decision.prompt_version == "verify_repair@v11"
    assert decision.policy_version == "v-test"
    assert decision.as_dict()["policy_version"] == "v-test"


def test_repair_attempts_stop_at_the_configured_bound_and_reject() -> None:
    router = ScriptedRouter(lambda keys, repair, call: dict.fromkeys(keys, "wrong_field"))
    verifier = Verifier(router, policy=_policy(repair_attempts_per_claim=2))
    run = verifier.verify_claims(_claims(1), text="alpha beta gamma")

    decision = run.decisions[0]
    assert run.repairs == 2
    assert len(router.calls) == 3  # one bundle + exactly the configured two repairs
    assert decision.status == "rejected"
    assert decision.verdict == "wrong_field"
    assert decision.reason == "verifier_wrong_field_after_repair"
    assert decision.repair_attempted is True
    assert decision.prompt_version == "verify_repair@v11"


def test_zero_repair_bound_rejects_on_the_first_bad_verdict_without_repair() -> None:
    router = ScriptedRouter(lambda keys, repair, call: dict.fromkeys(keys, "contradicted"))
    verifier = Verifier(router, policy=_policy(repair_attempts_per_claim=0))
    run = verifier.verify_claims(_claims(1), text="alpha beta gamma")

    decision = run.decisions[0]
    assert run.repairs == 0
    assert len(router.calls) == 1
    assert decision.status == "rejected"
    assert decision.verdict == "contradicted"
    assert decision.reason == "verifier_contradicted_repair_attempts_exhausted"
    assert decision.repair_attempted is False
    assert decision.prompt_version == "verify@v11"


def test_repair_bound_not_hit_behaves_as_before_and_second_repair_can_support() -> None:
    """Bound 3: a first-repair success spends one call; a second may support."""

    def first_repair_supports(keys: list[str], repair: bool, call: int) -> dict[str, str]:
        return dict.fromkeys(keys, "supported" if repair else "contradicted")

    verifier = Verifier(
        ScriptedRouter(first_repair_supports), policy=_policy(repair_attempts_per_claim=3)
    )
    run = verifier.verify_claims(_claims(1), text="alpha beta gamma")
    assert run.repairs == 1
    assert run.decisions[0].status == "supported"
    assert run.decisions[0].reason == "supported_after_repair"

    def second_repair_supports(keys: list[str], repair: bool, call: int) -> dict[str, str]:
        # Call 1 is the bundle, call 2 the first (bad) repair, call 3 the second.
        return dict.fromkeys(keys, "supported" if call >= 3 else "contradicted")

    verifier = Verifier(
        ScriptedRouter(second_repair_supports), policy=_policy(repair_attempts_per_claim=3)
    )
    run = verifier.verify_claims(_claims(1), text="alpha beta gamma")
    assert run.repairs == 2
    assert run.decisions[0].status == "supported"
    assert run.decisions[0].reason == "supported_after_repair"
    assert run.decisions[0].prompt_version == "verify_repair@v11"


def test_repair_verification_record_stamps_repair_prompt_and_policy_version() -> None:
    claims = RecordingClaims()

    def verdict(keys: list[str], repair: bool, call: int) -> dict[str, str]:
        return dict.fromkeys(keys, "supported" if repair else "contradicted")

    verifier = Verifier(
        ScriptedRouter(verdict),
        claims=claims,
        policy=_policy(policy_version="v-test", repair_attempts_per_claim=2),
    )
    verifier.verify_claims(_claims(1), text="alpha beta gamma")

    assert len(claims.writes) == 1
    notes = claims.writes[0][1].notes
    assert notes["prompt_version"] == "verify_repair@v11"
    assert notes["policy_version"] == "v-test"
    assert notes["policy"]["repair_attempts_per_claim"] == 2
    assert notes["repair_attempted"] is True


def test_repair_notes_carry_the_repair_rationale_beside_the_coded_reason() -> None:
    """The coded reason stays stable; the deciding judgement's stated why
    travels in ``rationale`` (decision + persisted verification notes)."""
    claims = RecordingClaims()

    class ReasonRouter:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, purpose, schema, system, user, input_ref):
            self.calls += 1
            keys = KEY_RE.findall(user)
            if self.calls == 1:
                verdict, reason = "contradicted", "first pass: the number sits in another row"
            else:
                verdict, reason = "supported", "repair: the row label ties it to this intake"
            return VerdictBundle.model_validate(
                {"judgements": [{"key": k, "verdict": verdict, "reason": reason} for k in keys]}
            )

    verifier = Verifier(ReasonRouter(), claims=claims, policy=_policy())
    run = verifier.verify_claims(_claims(1), text="alpha beta gamma")

    decision = run.decisions[0]
    assert decision.status == "supported"
    assert decision.reason == "supported_after_repair"
    assert decision.rationale == "repair: the row label ties it to this intake"
    notes = claims.writes[0][1].notes
    assert notes["reason"] == "supported_after_repair"
    assert notes["rationale"] == "repair: the row label ties it to this intake"


def test_verify_policy_loads_version_and_repair_bound_from_config(registry) -> None:
    policy = VerifyPolicy.load(registry.models)
    assert policy is not None
    assert policy.policy_version == "v9"
    assert policy.repair_attempts_per_claim == 1


def test_verify_policy_load_preserves_a_zero_repair_bound() -> None:
    from fmd.config.models import BudgetsConfig, ModelsConfig, ProfileConfig

    models = ModelsConfig(
        providers={},
        profiles={
            "verify": ProfileConfig(
                provider="local", policy_version="v9", repair_attempts_per_claim=0
            )
        },
        budgets=BudgetsConfig(),
    )
    policy = VerifyPolicy.load(models)
    assert policy is not None
    assert policy.policy_version == "v9"
    assert policy.repair_attempts_per_claim == 0
    with pytest.raises(ValueError, match="repair_attempts_per_claim"):
        VerifyPolicy(repair_attempts_per_claim=-1)


class CorrectedRouter:
    """Scripted repair that also returns a corrected quote, recording calls."""

    def __init__(
        self, verdict: str, corrected: str | None = None, repair_verdict: str | None = None
    ) -> None:
        self.verdict = verdict
        self.corrected = corrected
        self.repair_verdict = repair_verdict
        self.calls: list[str] = []

    def call(self, purpose, schema, system, user, input_ref):
        self.calls.append(user)
        keys = KEY_RE.findall(user)
        repair = "PREVIOUS VERDICT" in user
        chosen = (self.repair_verdict or self.verdict) if repair else self.verdict
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {
                        "key": key,
                        "verdict": chosen,
                        "reason": "scripted",
                        "corrected_quote": self.corrected if repair else None,
                    }
                    for key in keys
                ]
            }
        )


def _exam_claim(predicate: str, value: Any, text: str, quote: str | None = None) -> ClaimView:
    evidence = quote or text
    start = text.index(evidence)
    return ClaimView(
        key="k1",
        predicate=predicate,
        quote=evidence,
        char_start=start,
        char_end=start + len(evidence),
        claim_id=1,
        value=value,
    )


def test_overlap_repair_is_not_a_blind_wrong_field_rejection(registry) -> None:
    """The repair's wrong_field is validated against the declared overlap."""
    text = "MHT CET (PCB) 2027 - State CET Cell, Maharashtra"
    claim = _exam_claim("exam.scope", "State", text, "State CET Cell, Maharashtra")
    router = CorrectedRouter("wrong_field")

    run = Verifier(router, policy=_policy(), predicates=registry.predicates).verify_claims(
        [claim], text=text
    )

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.reason == "verifier_wrong_field_after_repair:belongs_to_overlap"
    assert decision.reason != "verifier_wrong_field_after_repair"
    assert decision.belongs_to is None  # several text siblings accept it: no single move
    # The accepted group members are stamped, never a bare overlap + null.
    assert set(decision.belongs_to_group) == {"exam.name", "exam.state"}
    assert set(decision.as_dict()["belongs_to_group"]) == {"exam.name", "exam.state"}
    # The repair question names the neighbours instead of re-asking the broad field.
    assert "exam.state" in router.calls[1] and "exam.name" in router.calls[1]


def test_overlap_group_members_are_stamped_in_verification_notes(registry) -> None:
    """The persisted notes carry the full accepted group (extract phase-3)."""
    claims = RecordingClaims()
    text = "MHT CET (PCB) 2027 - State CET Cell, Maharashtra"
    claim = _exam_claim("exam.scope", "State", text, "State CET Cell, Maharashtra")
    router = CorrectedRouter("wrong_field")

    Verifier(router, claims=claims, policy=_policy(), predicates=registry.predicates).verify_claims(
        [claim], text=text
    )

    assert len(claims.writes) == 1
    notes = claims.writes[0][1].notes
    assert notes["belongs_to"] is None
    assert set(notes["belongs_to_group"]) == {"exam.name", "exam.state"}


def test_overlap_repair_names_the_field_when_one_schema_accepts_the_value(registry) -> None:
    text = "RUHS CUET-2026"
    claim = _exam_claim("exam.cycle_year", "RUHS CUET-2026", text)
    router = CorrectedRouter("wrong_field")

    run = Verifier(router, policy=_policy(), predicates=registry.predicates).verify_claims(
        [claim], text=text
    )

    decision = run.decisions[0]
    assert decision.belongs_to == "exam.name"
    assert decision.reason == "verifier_wrong_field_after_repair:belongs_to:exam.name"


def test_repair_without_a_declared_overlap_keeps_the_plain_reason(registry) -> None:
    claim = _exam_claim("seats.intake", 20, "Intake 20")
    router = CorrectedRouter("wrong_field")

    run = Verifier(router, policy=_policy(), predicates=registry.predicates).verify_claims(
        [claim], text="Intake 20"
    )

    assert run.decisions[0].reason == "verifier_wrong_field_after_repair"
    assert run.decisions[0].belongs_to is None


def test_corrected_quote_is_recorded_only_when_it_resolves_in_the_window(registry) -> None:
    text = "MHT CET (PCB) 2027 - State CET Cell, Maharashtra"
    claim = _exam_claim("exam.scope", "State", text, "State CET Cell, Maharashtra")

    paraphrased = CorrectedRouter(
        "wrong_field", corrected="the State CET Cell of Maharashtra", repair_verdict="supported"
    )
    run = Verifier(paraphrased, policy=_policy(), predicates=registry.predicates).verify_claims(
        [claim], text=text
    )
    assert run.decisions[0].corrected_quote is None  # never a fabricated span

    verbatim = CorrectedRouter(
        "wrong_field", corrected="State CET Cell, Maharashtra", repair_verdict="supported"
    )
    run = Verifier(verbatim, policy=_policy(), predicates=registry.predicates).verify_claims(
        [claim], text=text
    )
    assert run.decisions[0].corrected_quote == "State CET Cell, Maharashtra"


# --------------------------------------------------------------------------- row context (scripted)


class PayloadRouter:
    """Answers from the exact field payload it saw, recording every call."""

    def __init__(self, decide: Any) -> None:
        self.decide = decide
        self.calls: list[dict[str, Any]] = []

    def call(self, purpose, schema, system, user, input_ref):
        payload = json.loads(user[user.index("{") : user.rindex("}") + 1])
        fields = payload.get("fields", [payload])
        self.calls.append({"user": user, "repair": "PREVIOUS VERDICT" in user, "fields": fields})
        verdicts = {field["key"]: self.decide(field, self.calls[-1]["repair"]) for field in fields}
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {"key": key, "verdict": verdict, "reason": "scripted"}
                    for key, verdict in verdicts.items()
                ]
            }
        )


def _row_claim(key: str, context: str) -> ClaimView:
    start = ROW_PAGE.index(MLT_QUOTE)
    return ClaimView(
        key=key,
        # A row-scoped intake: the counterfactual is about the row, not the
        # aggregate (an aggregate with no aggregate wording is guarded apart).
        predicate="seats.intake",
        quote=MLT_QUOTE,
        char_start=start,
        char_end=start + len(MLT_QUOTE),
        value=20,
        context=context,
        row_label=MLT_LABEL,
        column_header="Intake",
        context_span=(ROW_PAGE.index(context), ROW_PAGE.index(context) + len(context)),
    )


def test_counterfactual_same_value_two_rows_one_supported_one_rejected(registry) -> None:
    """Same quote span, two different row contexts: the model must see both."""
    seen_contexts: list[str] = []

    def decide(field: dict[str, Any], _repair: bool) -> str:
        seen_contexts.append(field.get("context") or "")
        if field.get("context") == STANLEY:
            return "supported"
        return "wrong_field"

    router = PayloadRouter(decide)
    verifier = Verifier(router, policy=_policy(), predicates=registry.predicates)
    run = verifier.verify_claims(
        [_row_claim("stanley", STANLEY), _row_claim("chengalpattu", CHENGALPATTU)],
        text=ROW_PAGE,
    )
    decisions = {decision.key: decision for decision in run.decisions}
    assert decisions["stanley"].status == "supported"
    assert decisions["chengalpattu"].status == "rejected"
    assert decisions["chengalpattu"].verdict == "wrong_field"
    assert decisions["chengalpattu"].reason == "verifier_wrong_field_after_repair"
    # Both contexts reached the model; the claimed value never did.
    assert STANLEY in seen_contexts and CHENGALPATTU in seen_contexts
    for call in router.calls:
        assert '"value"' not in call["user"]
        for field in call["fields"]:
            assert field.get("column_header") == "Intake"
            assert field.get("row_label") == MLT_LABEL


def test_row_context_widens_the_window_to_cover_the_row() -> None:
    # The context anchor sits far above the quote but within the window budget.
    page = STANLEY + "\n" + ("padding text " * 20) + "\n" + MLT_QUOTE
    start = page.index(MLT_QUOTE)
    view = ClaimView(
        key="k1",
        predicate="seats.total",
        quote=MLT_QUOTE,
        char_start=start,
        char_end=start + len(MLT_QUOTE),
        context=STANLEY,
        context_span=(0, len(STANLEY)),
    )
    assert seed_span(view, chars=400) == (0, start + len(MLT_QUOTE))
    router = PayloadRouter(lambda _field, _repair: "supported")
    verifier = Verifier(router, policy=_policy(window_chars=400))
    verifier.verify_claims([view], text=page)
    # The window the model saw contains both the quote and the row context.
    window = router.calls[0]["user"].split("<<<\n")[1].split("\n>>>")[0]
    assert MLT_QUOTE in window and STANLEY in window


def test_row_context_never_blows_the_window_budget() -> None:
    """A block wider than window_chars falls back to the quote-centred window."""
    page = STANLEY + "\n" + ("padding " * 400) + MLT_QUOTE
    start = page.index(MLT_QUOTE)
    view = ClaimView(
        key="k1",
        predicate="seats.total",
        quote=MLT_QUOTE,
        char_start=start,
        char_end=start + len(MLT_QUOTE),
        context=STANLEY,
        context_span=(0, len(STANLEY)),
    )
    assert seed_span(view, chars=200) == (start, start + len(MLT_QUOTE))
    lo, hi, window = bounded_window(page, *seed_span(view, chars=200), chars=200)
    assert lo <= start and hi >= start + len(MLT_QUOTE)
    assert len(window) <= 200 + 20


# --------------------------------------------------------------------------- budget discipline


def test_claim_cap_marks_the_remainder_unverified() -> None:
    router = ScriptedRouter(lambda keys, repair, _call: dict.fromkeys(keys, "supported"))
    claims = RecordingClaims()
    verifier = Verifier(
        router, claims=claims, policy=_policy(max_claims_per_run=2, bundle_fields=1)
    )
    run = verifier.verify_claims(_claims(5), text="alpha beta gamma delta epsilon zeta")

    assert run.budget_exhausted is True
    counts = run.counts()
    assert counts["supported"] == 2
    assert counts["unverified"] == 3
    assert [item[1].status for item in claims.writes].count("unverified") == 3
    assert all(item[1].notes["reason"] == "budget_exhausted" for item in claims.writes[2:])


def test_spend_cap_uses_configured_pricing() -> None:
    policy = _policy(
        provider="openai",
        max_usd_per_run=0.001,
        bundle_fields=1,
        input_tokens_per_call=1000,
        input_per_mtok=1.0,
    )
    assert policy.cost_per_call == 0.001
    router = ScriptedRouter(lambda keys, repair, _call: dict.fromkeys(keys, "supported"))
    verifier = Verifier(router, policy=policy)
    run = verifier.verify_claims(_claims(4), text="alpha beta gamma")
    assert run.budget_exhausted is True
    assert run.counts()["supported"] == 1
    assert run.counts()["unverified"] == 3


def test_local_provider_is_never_stopped_by_the_usd_cap() -> None:
    """A free local verifier has no spend to bound: the USD cap is paid-only.

    Same pricing as the paid test above, so the only difference is the
    provider: if the cap leaked into the local path, this run would stop after
    one bundle exactly like the paid one.
    """
    policy = _policy(
        provider="local",
        max_usd_per_run=0.001,
        bundle_fields=1,
        input_tokens_per_call=1000,
        input_per_mtok=1.0,
    )
    assert policy.usd_cap == 0.0
    router = ScriptedRouter(lambda keys, repair, _call: dict.fromkeys(keys, "supported"))
    verifier = Verifier(router, policy=policy)
    run = verifier.verify_claims(_claims(4), text="alpha beta gamma")
    assert run.budget_exhausted is False
    assert run.counts()["supported"] == 4
    assert run.counts()["unverified"] == 0


def test_verify_drains_a_600_claim_backlog_under_the_policy_intake(registry, pg_url) -> None:
    """A 600-claim backlog drains completely with the default queue intake.

    The defect: CLI/runner/repository hardcoded a 500-claim intake while
    ``config/models.yaml:profiles.verify.max_claims_per_run`` allowed 10,000,
    so 100 of 600 claims silently stayed unverified. Intake must be derived
    from the policy cap and ``remaining`` must measure the true backlog left.
    """
    import uuid

    import psycopg

    from fmd.db import Database, run_migrations

    policy = VerifyPolicy.load(registry.models)
    assert policy is not None
    assert policy.max_claims_per_run >= 10_000
    assert policy.provider == "local"
    assert policy.usd_cap == 0.0

    # Own schema: ``remaining`` is a global queue count, so the shared session
    # schema's leftovers from other tests must not pollute this backlog.
    schema = "test_" + uuid.uuid4().hex[:12]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=4)
    run_migrations(database)
    try:
        _verify_backlog_drain_scenario(database, policy, registry)
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _verify_backlog_drain_scenario(database: Any, policy: VerifyPolicy, registry: Any) -> None:
    from fmd.db.repositories import (
        ClaimCreate,
        ClaimsRepo,
        DocumentsRepo,
        DocumentUpsert,
        EntitiesRepo,
        EntityCreate,
        ExtractionCreate,
        ExtractionsRepo,
        SnapshotCreate,
        SnapshotsRepo,
    )
    from fmd.orchestrate.ledger import RunSummary, utcnow

    entity = EntitiesRepo(database).create(
        EntityCreate(kind="institution", canonical_name="Verify Backlog Institute")
    )
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(url="https://backlog.example.ac.in/fees", domain="backlog.example.ac.in")
    )
    snapshot = SnapshotsRepo(database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256="0" * 64,
            bytes_path="/tmp/does-not-need-to-exist",
            content_type="text/plain",
        )
    )
    text = "Tuition fee 85000"
    extraction = ExtractionsRepo(database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.extract",
            text=text,
            model="fixture-model",
            prompt_version="curriculum@v11",
        )
    )
    claims = ClaimsRepo(database)
    for index in range(600):
        claims.create(
            ClaimCreate(
                extraction_id=extraction.id,
                entity_id=entity.id,
                predicate=f"backlog.field_{index}",
                value=index,
                quote=text,
                char_start=0,
                char_end=len(text),
            )
        )
    assert len(claims.list_unverified(limit=10_000)) == 600

    verifier = Verifier(
        router=ScriptedRouter(lambda keys, repair, _call: dict.fromkeys(keys, "supported")),
        claims=claims,
        policy=policy,
        predicates=registry.predicates,
    )
    run = verify_pending(claims=claims, extractions=ExtractionsRepo(database), verifier=verifier)
    remaining = len(claims.list_unverified(limit=10_000))

    assert run.budget_exhausted is False
    assert run.counts()["attempted"] == 600
    assert run.counts()["supported"] == 600
    assert run.counts()["unverified"] == 0
    assert remaining == 0
    assert claims.list_unverified() == []
    assert claims.count_unverified() == 0

    summary = RunSummary(run_id="verify-backlog", stage="verify", started_at=utcnow())
    record_summary(summary, run, remaining=remaining)
    assert summary.counts["remaining"] == 0
    assert summary.metadata["verifier"]["remaining"] == 0


def test_cost_per_1k_claims_is_config_driven() -> None:
    policy = _policy(
        bundle_fields=8,
        input_tokens_per_call=900,
        output_tokens_per_call=120,
        input_per_mtok=0.10,
        output_per_mtok=0.40,
    )
    report = cost_per_1k_claims(policy)
    assert report["calls"] == 125
    assert report["input_tokens"] == 112_500
    assert report["output_tokens"] == 15_000
    expected = 125 * (900 / 1_000_000 * 0.10 + 120 / 1_000_000 * 0.40)
    assert report["usd"] == round(expected, 8)


# --------------------------------------------------------------------------- persistence


def test_verification_persists_only_its_own_columns() -> None:
    claims = RecordingClaims()
    router = ScriptedRouter(lambda keys, repair, _call: dict.fromkeys(keys, "supported"))
    verifier = Verifier(router, claims=claims, policy=_policy())
    verifier.verify_claims(_claims(2), text="alpha beta gamma")

    assert len(claims.writes) == 2
    for claim_id, verification in claims.writes:
        assert claim_id in {1, 2}
        assert verification.status == "supported"
        assert verification.verified_by is None  # scripted router has no profile
        assert verification.notes["prompt_version"] == "verify@v11"
        assert verification.notes["policy_version"] == "v1"
        assert verification.notes["verdict"] == "supported"


def test_metrics_never_count_unverified_as_caught() -> None:
    class Decision:
        def __init__(self, key: str, status: str) -> None:
            self.key = key
            self.status = status
            self.verdict = None
            self.reason = None

    metrics = verification_metrics(
        [
            Decision("a", "supported"),
            Decision("b", "rejected"),
            Decision("c", "supported"),
            Decision("d", "unverified"),
        ],
        {"a": "fabricated", "b": "fabricated", "c": "correct", "d": "correct"},
    )
    assert metrics.fabrication_caught == 1
    assert metrics.false_accepts == 1
    assert metrics.correct_rejected == 0
    assert metrics.verified_rate == 3 / 4


def test_fixture_manifest_is_json_and_quotes_resolve() -> None:
    manifest = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    text = (CASE_DIR / manifest["text_file"]).read_text(encoding="utf-8")
    for claim in manifest["claims"]:
        assert claim["quote"] in text


# --------------------------------------------------------------------------- persistence (DB)


def test_claim_verification_roundtrip_never_mutates_content(registry, pg_database) -> None:
    from fmd.db.repositories import (
        ClaimCreate,
        ClaimsRepo,
        ClaimVerification,
        DocumentsRepo,
        DocumentUpsert,
        EntitiesRepo,
        EntityCreate,
        ExtractionCreate,
        ExtractionsRepo,
        SnapshotCreate,
        SnapshotsRepo,
    )

    entities = EntitiesRepo(pg_database)
    entity = entities.create(
        EntityCreate(kind="institution", canonical_name="Verification Fixture Institute")
    )
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(url="https://verify.example.ac.in/placement", domain="verify.example.ac.in")
    )
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256="0" * 64,
            bytes_path="/tmp/does-not-need-to-exist",
            content_type="text/plain",
        )
    )
    text = "Placement rate: 80%"
    extraction = ExtractionsRepo(pg_database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.extract",
            text=text,
            model="fixture-model",
            prompt_version="placement_report@v1",
        )
    )
    claims = ClaimsRepo(pg_database)
    claim = claims.create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=entity.id,
            predicate="placement.rate",
            value=0.8,
            unit="ratio",
            quote="Placement rate: 80%",
            char_start=0,
            char_end=len(text),
        )
    )
    assert claim.verification_status == "unverified"
    assert claim.id in {row.id for row in claims.list_unverified(limit=10_000)}

    updated = claims.record_verification(
        claim.id,
        ClaimVerification(
            status="rejected",
            verified_by="recorded-verifier",
            notes={"verdict": "absent", "prompt_version": "verify@v1"},
        ),
    )

    assert updated.verification_status == "rejected"
    assert updated.verified_by == "recorded-verifier"
    assert updated.verified_at is not None
    assert updated.verification_notes["verdict"] == "absent"
    # Content columns are byte-identical.
    assert (updated.value, updated.quote, updated.char_start, updated.char_end) == (
        claim.value,
        claim.quote,
        claim.char_start,
        claim.char_end,
    )
    assert updated.confidence == claim.confidence
    assert claim.id not in {row.id for row in claims.list_unverified(limit=10_000)}
    assert claim.id in {row.id for row in claims.list_review_queue(limit=10_000)}


def test_reconciler_review_request_is_not_reverified_and_queues_for_a_human(pg_database) -> None:
    """A needs-review marker is a human request, not pending verification.

    Re-verifying such a claim cannot resolve the contradiction between claims
    and would overwrite the marker every cycle (the measured loop); the queue
    must still show it, even though its content verdict stays supported.
    """
    from fmd.db.repositories import (
        ClaimCreate,
        ClaimsRepo,
        ClaimVerification,
        DocumentsRepo,
        DocumentUpsert,
        EntitiesRepo,
        EntityCreate,
        ExtractionCreate,
        ExtractionsRepo,
        SnapshotCreate,
        SnapshotsRepo,
    )

    entities = EntitiesRepo(pg_database)
    entity = entities.create(
        EntityCreate(kind="institution", canonical_name="Reconcile Queue Institute")
    )
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(url="https://reconcile.example.ac.in/ugc", domain="reconcile.example.ac.in")
    )
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256="1" * 64,
            bytes_path="/tmp/does-not-need-to-exist",
            content_type="text/plain",
        )
    )
    text = '"status": "2(f)"'
    extraction = ExtractionsRepo(pg_database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.ingest.inventory",
            text=text,
            prompt_version="inventory@v1",
        )
    )
    claims = ClaimsRepo(pg_database)
    marked = claims.create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=entity.id,
            predicate="accreditation.institution_recognition_status",
            value="recognised",
            unit="text",
            qualifier={"raw_value": "2(f)"},
            quote=text,
            char_start=0,
            char_end=len(text),
        )
    )
    plain = claims.create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=entity.id,
            predicate="accreditation.institution_recognition_status",
            value="recognised",
            unit="text",
            qualifier={"raw_value": "12B"},
            quote=text,
            char_start=0,
            char_end=len(text),
        )
    )
    claims.record_verification(
        marked.id,
        ClaimVerification(
            status="supported",
            verified_by="ugc_inventory_json",
            notes={
                "recognition_reconcile": {
                    "decision": "needs_review",
                    "reason": "state_conflict",
                    "candidates": [marked.id, plain.id],
                }
            },
        ),
    )

    pending = {row.id for row in claims.list_unverified(limit=10_000)}
    assert marked.id not in pending
    assert plain.id in pending
    queued = {row.id for row in claims.review_queue(limit=1_000).items}
    assert marked.id in queued
    assert marked.id in {row.id for row in claims.list_review_queue(limit=10_000)}


# --------------------------------------------------------------------------- measured rejections


def test_measured_verification_rejections_stay_rejected(registry) -> None:
    """The six verifier-testable rejections from the scale-50 run.

    Every claim is a quote that resolves in its window but is not the field's
    evidence: a legislative establishment clause for `accreditation.body`, a
    passed Bill for the institution recognition and the body, a curriculum
    authority for the programme recognition, and a class count for
    `placement.eligible_count`. The recorded answers are the model's real ones
    (354/360/372 wrong_field and wrong_field again after their one repair,
    367/368 absent, 364 supported) so this fixture pins two things at once:
    the verifier keeps rejecting them, and 364 is rejected by the
    deterministic scope guard even when the model accepts it.
    """
    case = load_case(REJECTIONS_CASE_DIR)
    router = build_router(registry.models, mock=True, fixtures_dir=str(case.fixtures_dir))
    verifier = Verifier(router, predicates=registry.predicates)
    run, metrics = run_case(case, verifier)

    decisions = {decision.key: decision for decision in run.decisions}
    assert set(decisions) == {
        "claim-354",
        "claim-360",
        "claim-364",
        "claim-367",
        "claim-368",
        "claim-372",
    }
    # The Bill quotes state no recognition at all: absent rejects immediately.
    for key in ("claim-367", "claim-368"):
        assert decisions[key].status == "rejected"
        assert decisions[key].verdict == "absent"
        assert decisions[key].repair_attempted is False
    # The wrong-field quotes survive their one repair as wrong_field.
    for key in ("claim-354", "claim-360", "claim-372"):
        assert decisions[key].status == "rejected"
        assert decisions[key].verdict == "wrong_field"
        assert decisions[key].repair_attempted is True
    # The model called the class count supported; the scope guard decides it.
    assert decisions["claim-364"].status == "rejected"
    assert decisions["claim-364"].verdict == "wrong_field"
    assert decisions["claim-364"].reason == "scope_term_missing:placement.eligible_count"
    assert decisions["claim-364"].repair_attempted is False

    payload = metrics.as_dict()
    assert payload["fabrication_caught"] == 6
    assert payload["fabricated_total"] == 6
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0
    assert payload["verified_rate"] == 1.0
    assert run.repairs == 3


def test_measured_verification_rejections_eval_reports_the_same_numbers(registry) -> None:
    payload = evaluate_fixture_dir(REJECTIONS_CASE_DIR, registry)
    assert payload["fabrication_caught"] == 6
    assert payload["false_accepts"] == 0
    assert payload["correct_rejected"] == 0
    assert payload["verified_rate"] == 1.0
    assert payload["repairs"] == 3


# ------------------------------------------------ pending-claim server window


class _PendingClaims:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows

    def list_unverified(self, *, limit: int) -> list[Any]:
        return self.rows[:limit]


class _Extractions:
    def __init__(self, texts: dict[int, str]) -> None:
        self.texts = texts

    def get(self, extraction_id: int) -> Any:
        text = self.texts.get(extraction_id)
        return None if text is None else SimpleNamespace(text=text)


class _EventVerifier:
    """A verifier stub that records the model call."""

    prompt = SimpleNamespace(ref="verify@v1")
    model = "test-verifier"

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def start_run(self) -> None:
        pass

    def verify_claims(self, claims: list[Any], *, text: str) -> VerificationRun:
        self.events.append("llm")
        return VerificationRun(calls=1)


class _RecordingPhase:
    """One text-model server window: records start/stop, can fail to start."""

    def __init__(self, events: list[str], *, error: Exception | None = None) -> None:
        self.events = events
        self.error = error

    def __enter__(self):
        self.events.append("server.start")
        if self.error is not None:
            raise self.error
        return self

    def __exit__(self, *_exc_info) -> bool:
        self.events.append("server.stop")
        return False


def _claim(claim_id: int, extraction_id: int) -> SimpleNamespace:
    return SimpleNamespace(id=claim_id, extraction_id=extraction_id)


def test_verify_pending_starts_the_server_before_the_first_call_and_stops_after() -> None:
    """The verify stage owns the text model around its calls, then stops it."""
    events: list[str] = []

    run = verify_pending(
        claims=_PendingClaims([_claim(1, 10)]),
        extractions=_Extractions({10: "source text"}),
        verifier=_EventVerifier(events),
        server_phase=lambda: _RecordingPhase(events),
    )

    assert events == ["server.start", "llm", "server.stop"]
    assert run.calls == 1


def test_verify_pending_with_an_empty_queue_never_starts_the_server() -> None:
    """Nothing pending: no model call, so no server is loaded."""
    events: list[str] = []

    run = verify_pending(
        claims=_PendingClaims([]),
        extractions=_Extractions({}),
        verifier=_EventVerifier(events),
        server_phase=lambda: _RecordingPhase(events),
    )

    assert events == []
    assert run.calls == 0


def test_verify_pending_server_start_failure_propagates_and_no_call_happens() -> None:
    """A server that cannot start is the real error, never a degraded call."""
    from fmd.orchestrate.gpu_phases import ServerControlError

    events: list[str] = []
    error = ServerControlError("server script start exited 1: no GGUF weights")

    with pytest.raises(ServerControlError, match="no GGUF weights"):
        verify_pending(
            claims=_PendingClaims([_claim(1, 10)]),
            extractions=_Extractions({10: "source text"}),
            verifier=_EventVerifier(events),
            server_phase=lambda: _RecordingPhase(events, error=error),
        )

    assert events == ["server.start"]
