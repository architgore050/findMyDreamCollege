"""Exact duration conversion policy for months fields (offline, no network).

The measured failure: a curriculum duration printed as "four years" was
extracted and converted to 48 months, then the verifier rejected it because the
quote does not print months. The policy converts the printed expression itself
and checks the arithmetic against the claim value, which never reaches the
model.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import pytest

from fmd.verify.duration import read_duration
from fmd.verify.policy import VerifyPolicy
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView
from fmd.verify.verifier import Verifier

KEY_RE = re.compile(r'"key":\s*"([^"]+)"')


class RecordingRouter:
    """Deterministic provider stub: one scripted verdict, every call recorded."""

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


class RecordingClaims:
    def __init__(self) -> None:
        self.writes: list[tuple[int, Any]] = []

    def record_verification(self, claim_id: int, verification: Any) -> None:
        self.writes.append((claim_id, verification))


def _policy() -> VerifyPolicy:
    return VerifyPolicy(window_chars=1200, bundle_fields=8, max_claims_per_run=500)


def _verifier(registry, router: RecordingRouter, **kwargs: Any) -> Verifier:
    return Verifier(router, policy=_policy(), predicates=registry.predicates, **kwargs)


def _claim(
    predicate: str, quote: str, value: Any, key: str = "k1", text: str | None = None
) -> ClaimView:
    source = quote if text is None else text
    start = source.index(quote)
    return ClaimView(
        key=key,
        predicate=predicate,
        quote=quote,
        char_start=start,
        char_end=start + len(quote),
        value=value,
    )


# --------------------------------------------------------------------- the parser


@pytest.mark.parametrize(
    ("quote", "months"),
    [
        ("4 years", 48),
        ("four years", 48),
        ("4 year", 48),
        ("3.5 years", 42),
        ("three and a half years", 42),
        ("Three Years and Half Year", 42),
        ("three years six months", 42),
        ("4 years (48 months)", 48),
        ("a year", 12),
        ("half year", 6),
        ("Duration: 4 Years (8 Semesters)", 48),
    ],
)
def test_read_duration_exact_expressions(quote: str, months: int) -> None:
    reading = read_duration(quote)
    assert reading is not None and reading.months == months, reading


@pytest.mark.parametrize(
    "quote",
    [
        "about four years",
        "approximately 4 years",
        "nearly four years",
        "at least four years",
        "3-4 years",
        "3 to 4 years",
        "between 3 and 4 years",
        "4+ years",
        "4 years or more",
        "1.3 years",  # 15.6 months: not a whole month count
        "3 years and 1 year",
    ],
)
def test_read_duration_never_accepts_ambiguous_or_inexact(quote: str) -> None:
    """A duration is read but refused: the policy rejects instead of deferring."""
    reading = read_duration(quote)
    assert reading is not None and reading.months is None, reading


@pytest.mark.parametrize("quote", ["48 months", "Duration (months): 24", "no duration here"])
def test_read_duration_has_no_opinion_when_already_months(quote: str) -> None:
    assert read_duration(quote) is None


# ------------------------------------------------------------------ the verifier


def test_exact_year_expression_supports_the_converted_months(registry) -> None:
    """The model's measured rejection is overridden: 4 years is exactly 48 months."""
    quote = "Duration: four years"
    router = RecordingRouter("contradicted")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([_claim("curriculum.duration_months", quote, 48)], text=quote)

    decision = run.decisions[0]
    assert decision.status == "supported"
    assert decision.verdict == "supported"
    assert decision.reason == "duration_unit_conversion:curriculum.duration_months"
    assert decision.derived_from == "four years"
    assert decision.verified_by == "duration_policy"  # not the model's verdict
    assert router.calls == []  # deterministic: no model call is spent


def test_three_years_and_half_year_supports_42(registry) -> None:
    quote = "Three Years and Half Year"
    router = RecordingRouter("contradicted")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([_claim("curriculum.duration_months", quote, 42)], text=quote)

    decision = run.decisions[0]
    assert decision.status == "supported"
    assert decision.derived_from == quote
    assert router.calls == []


def test_year_expression_mismatch_is_rejected_even_when_the_model_accepts(
    registry,
) -> None:
    quote = "Duration: four years"
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([_claim("curriculum.duration_months", quote, 36)], text=quote)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "contradicted"
    assert decision.reason == "duration_conversion_mismatch:curriculum.duration_months"
    assert decision.derived_from == "four years"


def test_approximate_year_expression_is_rejected(registry) -> None:
    quote = "about four years"
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([_claim("curriculum.duration_months", quote, 48)], text=quote)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "contradicted"
    assert decision.reason == "duration_expression_ambiguous:curriculum.duration_months"


def test_a_range_is_not_a_single_duration(registry) -> None:
    quote = "3-4 years"
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([_claim("curriculum.duration_months", quote, 48)], text=quote)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.reason == "duration_expression_ambiguous:curriculum.duration_months"


def test_month_quote_is_left_to_the_model_as_before(registry) -> None:
    quote = "Duration (months): 24"
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([_claim("curriculum.duration_months", quote, 24)], text=quote)

    decision = run.decisions[0]
    assert decision.status == "supported"
    assert decision.derived_from is None
    assert len(router.calls) == 1  # the model still judges a months quote


def test_policy_and_model_claims_keep_their_own_decisions(registry) -> None:
    """One bundle-less claim decides deterministically, the other goes to the model."""
    text = "Duration: four years. Intake 20"
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)
    claims = [
        _claim("curriculum.duration_months", "four years", 48, key="duration", text=text),
        _claim("seats.intake", "Intake 20", 20, key="intake", text=text),
    ]

    run = verifier.verify_claims(claims, text=text)

    assert [decision.key for decision in run.decisions] == ["duration", "intake"]
    assert run.decisions[0].reason == "duration_unit_conversion:curriculum.duration_months"
    assert run.decisions[1].reason == "scripted"
    assert len(router.calls) == 1


def test_non_duration_predicate_is_untouched(registry) -> None:
    quote = "Intake 20"
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([_claim("seats.intake", quote, 20)], text=quote)

    assert run.decisions[0].status == "supported"
    assert len(router.calls) == 1


def test_derived_from_is_recorded_on_the_verification_notes(registry) -> None:
    quote = "Duration: four years"
    router = RecordingRouter("contradicted")
    claims = RecordingClaims()
    verifier = _verifier(registry, router, claims=claims)
    claim = replace(_claim("curriculum.duration_months", quote, 48), claim_id=7)

    verifier.verify_claims([claim], text=quote)

    claim_id, verification = claims.writes[0]
    assert claim_id == 7
    assert verification.status == "supported"
    assert verification.notes["derived_from"] == "four years"
    assert verification.notes["reason"] == "duration_unit_conversion:curriculum.duration_months"


def test_subspan_before_followed_by_internship_is_not_auto_supported(registry) -> None:
    """Doc208 evasion at the policy (2521 shape): the claim quotes ``three
    years`` = 36 from a sentence that continues ``followed by compulsory
    6 months rotatory internship``. The quote states no total, so the
    deterministic policy rejects instead of auto-supporting — with no
    model call spent."""
    text = "Programme: three years followed by compulsory 6 months rotatory internship\n"
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)
    claim = _claim("curriculum.duration_months", "three years", 36, key="duration", text=text)

    run = verifier.verify_claims([claim], text=text)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "contradicted"
    assert decision.reason == "duration_composite_internship:curriculum.duration_months"
    assert decision.verified_by == "duration_policy"
    assert router.calls == []


def test_including_form_subspan_still_auto_supports_the_stated_total(registry) -> None:
    """The ``including`` form states its total contains the component, so
    the guard does not fire: ``four years`` before ``including one year of
    Internship`` still supports 48 deterministically."""
    text = "Duration: four years including one year of Internship\n"
    router = RecordingRouter("contradicted")
    verifier = _verifier(registry, router)
    claim = _claim("curriculum.duration_months", "four years", 48, key="duration", text=text)

    run = verifier.verify_claims([claim], text=text)

    decision = run.decisions[0]
    assert decision.status == "supported"
    assert decision.reason == "duration_unit_conversion:curriculum.duration_months"
    assert router.calls == []
