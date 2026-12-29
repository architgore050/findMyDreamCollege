"""Deterministic date-value policy (verify-phase1 Fix 1, offline).

The measured failure (claim 1389): ``registration_closes`` published the
FIRST date of a printed range and verified supported, because the model
judges quote-vs-predicate value-blind. The policy recomputes extraction's
predicate-aware derivation from the quote and rejects deterministically on
mismatch (reject-only: agreement still goes to the model).
"""

from __future__ import annotations

import re
from typing import Any

from fmd.verify.policy import VerifyPolicy
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView
from fmd.verify.verifier import Verifier

KEY_RE = re.compile(r'"key":\s*"([^"]+)"')
RANGE_QUOTE = "Online registration starts on 10 October 2026 and closes on 18 October 2026"


class RecordingRouter:
    """Deterministic provider stub: scripted verdict, every call recorded."""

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


def _claim(predicate: str, quote: str, value: Any, key: str = "k1") -> ClaimView:
    return ClaimView(
        key=key,
        predicate=predicate,
        quote=quote,
        char_start=0,
        char_end=len(quote),
        claim_id=1,
        value=value,
    )


def _run(registry, claim: ClaimView, *, verdict: str = "supported"):
    router = RecordingRouter(verdict)
    run = _verifier(registry, router).verify_claims([claim], text=claim.quote)
    assert len(run.decisions) == 1
    return run.decisions[0], router


# --------------------------------------------------------------------- ranges


def test_closes_published_as_range_start_rejects_deterministically(registry) -> None:
    """1389 shape: closes=value=first date of the printed range."""
    claim = _claim("exam.registration_closes", RANGE_QUOTE, "2026-10-10")

    decision, router = _run(registry, claim)

    assert decision.status == "rejected"
    assert decision.reason == "date_value_mismatch:exam.registration_closes:expected=2026-10-18"
    assert decision.verified_by == "date_value_policy"
    assert router.calls == []


def test_closes_published_as_range_end_passes_to_the_model(registry) -> None:
    """Reject-only policy: agreement is no opinion, the model judges."""
    claim = _claim("exam.registration_closes", RANGE_QUOTE, "2026-10-18")

    decision, router = _run(registry, claim)

    assert decision.status == "supported"
    assert len(router.calls) == 1


def test_opens_published_as_range_end_rejects_with_first_expected(registry) -> None:
    claim = _claim("exam.registration_opens", RANGE_QUOTE, "2026-10-18")

    decision, router = _run(registry, claim)

    assert decision.status == "rejected"
    assert decision.reason == "date_value_mismatch:exam.registration_opens:expected=2026-10-10"
    assert router.calls == []


def test_opens_published_as_range_start_passes(registry) -> None:
    claim = _claim("exam.registration_opens", RANGE_QUOTE, "2026-10-10")

    decision, _router = _run(registry, claim)

    assert decision.status == "supported"


# ---------------------------------------------------------------- precision


def test_fabricated_day_on_month_precision_rejects(registry) -> None:
    claim = _claim("exam.registration_opens", "Registration opens up to March 2027", "2027-03-15")

    decision, router = _run(registry, claim)

    assert decision.status == "rejected"
    assert decision.reason == "date_value_mismatch:exam.registration_opens:expected=2027-03"
    assert router.calls == []


def test_month_precision_agreement_passes(registry) -> None:
    claim = _claim("exam.registration_opens", "Registration opens up to March 2027", "2027-03")

    decision, _router = _run(registry, claim)

    assert decision.status == "supported"


def test_time_printed_instant_agreement_passes(registry) -> None:
    claim = _claim(
        "exam.registration_closes",
        "The window closes up to 5:00 pm on 12/03/2027",
        "2027-03-12T11:30:00+00:00",
    )

    decision, _router = _run(registry, claim)

    assert decision.status == "supported"


def test_plain_date_against_time_printed_quote_rejects(registry) -> None:
    claim = _claim(
        "exam.registration_closes",
        "The window closes up to 5:00 pm on 12/03/2027",
        "2027-03-12",
    )

    decision, router = _run(registry, claim)

    assert decision.status == "rejected"
    assert decision.reason.startswith("date_value_mismatch:exam.registration_closes:expected=")
    assert router.calls == []


def test_single_date_predicate_with_multi_date_quote_rejects(registry) -> None:
    """A single-date predicate over a two-date span has no derived value."""
    claim = _claim(
        "accreditation.valid_until",
        "Valid from 1 April 2026 to 31 March 2027",
        "2027-03-31",
    )

    decision, router = _run(registry, claim)

    assert decision.status == "rejected"
    assert decision.reason == "date_value_unparseable:accreditation.valid_until"
    assert router.calls == []


# ------------------------------------------------------------------- sitting


def test_sitting_prose_string_value_rejects_shape(registry) -> None:
    """Legacy shape: the sentence itself sat as the sitting_dates value."""
    quote = "The examination will be conducted on 22 April 2027 and 23 April 2027"
    claim = _claim("exam.sitting_dates", quote, quote)

    decision, router = _run(registry, claim)

    assert decision.status == "rejected"
    assert decision.reason == "date_value_shape_not_date_list:exam.sitting_dates"
    assert decision.verified_by == "date_value_policy"
    assert router.calls == []


def test_sitting_iso_list_agreement_passes(registry) -> None:
    quote = "The examination will be conducted on 22 April 2027 and 23 April 2027"
    claim = _claim("exam.sitting_dates", quote, ["2027-04-22", "2027-04-23"])

    decision, _router = _run(registry, claim)

    assert decision.status == "supported"


def test_sitting_partial_list_rejects_with_full_expected(registry) -> None:
    quote = "The examination will be conducted on 22 April 2027 and 23 April 2027"
    claim = _claim("exam.sitting_dates", quote, ["2027-04-22"])

    decision, router = _run(registry, claim)

    assert decision.status == "rejected"
    assert decision.reason == (
        "date_value_mismatch:exam.sitting_dates:expected=2027-04-22,2027-04-23"
    )
    assert router.calls == []


# ------------------------------------------------------- fee aggregate guard


def test_semester_sum_as_first_year_total_rejects_coded(registry) -> None:
    """2228 shape: two semester rows summed, no printed total anywhere."""
    quote = "Semester I fee: INR 50,000 per semester\nSemester II fee: INR 50,000 per semester"
    claim = _claim("fee.total_first_year", quote, 100000)

    decision, _router = _run(registry, claim)

    assert decision.status == "rejected"
    assert decision.reason == "aggregate_scope_unstated:fee.total_first_year"


def test_genuine_printed_first_year_total_supports(registry) -> None:
    quote = "Total first year fee: INR 1,00,000 per annum"
    claim = _claim("fee.total_first_year", quote, 100000)

    decision, _router = _run(registry, claim)

    assert decision.status == "supported"
