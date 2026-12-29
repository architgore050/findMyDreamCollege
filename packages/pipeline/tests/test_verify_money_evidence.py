"""Deterministic money-evidence policy (offline, no network).

Doc301 claim 2699 shape: tuition 10769 INR borrowed ``document_single_token``
currency (``Rs.`` at chars 702-705) and a sibling period span ~1272 chars
away. The evidence span widened the verifier window to 1606 chars, the
``chars`` cap discarded the widening, and the model — told nothing outside
the window is evidence — false-rejected. The policy verifies the borrowed
evidence directly against the source text before any model call.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from fmd.verify.money_evidence import money_evidence_verdict, parse_period
from fmd.verify.policy import VerifyPolicy
from fmd.verify.prompts import load_prompt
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


def _doc301_shape(*, pad_before_quote: int = 1300, value: Any = 10769) -> tuple[str, ClaimView]:
    """Real doc301 geometry: period token first, currency token next, then a
    long pad, then the bare amount quote — distances past the 1200 window."""
    period_token = "per semester"
    head = f"Fee structure {period_token} note. All fees in Rs. per year.\n"
    quote = "Tuition fee 10769"
    pad = ("Annexure line for candidates. " * ((pad_before_quote // 29) + 1))[:pad_before_quote]
    text = head + pad + quote + "\n"
    period_start = text.index(period_token)
    token_start = text.index("Rs.")
    quote_start = text.index(quote)
    assert quote_start - token_start > 1200
    assert quote_start - period_start > 1200
    view = ClaimView(
        key="m1",
        predicate="fee.tuition",
        quote=quote,
        char_start=quote_start,
        char_end=quote_start + len(quote),
        value=value,
        currency_source="document_single_token",
        currency_token="Rs.",
        currency_span=(token_start, token_start + 3),
        period_source="fee.period",
        period_token=period_token,
        period_span=(period_start, period_start + len(period_token)),
    )
    return text, view


def test_money_evidence_supports_at_real_evidence_distances_without_a_call(registry) -> None:
    text, view = _doc301_shape()
    router = RecordingRouter("absent")  # the model's measured false reject
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([view], text=text)

    decision = run.decisions[0]
    assert decision.status == "supported"
    assert decision.verdict == "supported"
    assert decision.verified_by == "money_evidence_policy"
    assert decision.reason == "money_evidence:fee.tuition"
    assert router.calls == []  # deterministic: no verify call spent
    assert run.calls == 0
    evidence = decision.money_evidence
    assert evidence is not None
    assert evidence["currency_source"] == "document_single_token"
    assert evidence["currency_token"] == "Rs."
    assert evidence["currency_span"] == list(view.currency_span)  # type: ignore[arg-type]
    assert evidence["period_source"] == "fee.period"
    assert evidence["period"] == "per_semester"
    # Slice equality is the deterministic check itself:
    lo, hi = evidence["currency_span"]
    assert text[lo:hi] == "Rs."


def test_money_evidence_notes_carry_the_derivation_evidence(registry) -> None:
    text, view = _doc301_shape()
    router = RecordingRouter("absent")
    claims = RecordingClaims()
    verifier = _verifier(registry, router, claims=claims)
    claim = replace(view, claim_id=2699)

    verifier.verify_claims([claim], text=text)

    claim_id, verification = claims.writes[0]
    assert claim_id == 2699
    assert verification.status == "supported"
    assert verification.verified_by == "money_evidence_policy"
    notes_evidence = verification.notes["money_evidence"]
    assert notes_evidence["currency_source"] == "document_single_token"
    assert notes_evidence["currency_token"] == "Rs."
    assert notes_evidence["currency_span"] == list(view.currency_span)  # type: ignore[arg-type]
    assert notes_evidence["period_source"] == "fee.period"


def test_multi_token_claim_without_borrowed_evidence_falls_through(registry) -> None:
    """No single borrowed token (currency_source/token absent): nothing
    deterministic — the LLM path judges (and here rejects) as before."""
    text, view = _doc301_shape()
    view = replace(view, currency_source=None, currency_token=None, currency_span=None)
    router = RecordingRouter("absent")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([view], text=text)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verified_by != "money_evidence_policy"
    assert decision.money_evidence is None
    assert len(router.calls) == 1  # fell through to the model


def test_span_mismatch_token_falls_through(registry) -> None:
    """Cited span does not slice to the token: no deterministic support."""
    text, view = _doc301_shape()
    lo, hi = view.currency_span  # type: ignore[misc]
    view = replace(view, currency_span=(lo + 1, hi + 1))
    assert text[lo + 1 : hi + 1] != "Rs."
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([view], text=text)

    decision = run.decisions[0]
    assert decision.verified_by != "money_evidence_policy"
    assert decision.money_evidence is None
    assert len(router.calls) == 1  # fell through; the scripted model decides


def test_amount_not_printed_in_quote_falls_through(registry) -> None:
    text, view = _doc301_shape(value=99999)
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([view], text=text)

    assert run.decisions[0].verified_by != "money_evidence_policy"
    assert len(router.calls) == 1


def test_period_inside_span_supports_without_period_source(registry) -> None:
    """Period evidence alternative: the period token inside the quote span
    itself, with borrowed currency evidence beside it."""
    head = "All fees Rs. 100/- per year.\n"
    pad = "Annexure line for candidates. " * 50
    quote = "Tuition fee 10769 per semester"
    text = head + pad + quote + "\n"
    token_start = text.index("Rs.")
    quote_start = text.index(quote)
    assert quote_start - token_start > 1200
    view = ClaimView(
        key="m1",
        predicate="fee.tuition",
        quote=quote,
        char_start=quote_start,
        char_end=quote_start + len(quote),
        value=10769,
        currency_source="document_single_token",
        currency_token="Rs.",
        currency_span=(token_start, token_start + 3),
        period_source=None,
        period_token=None,
        period_span=None,
    )
    router = RecordingRouter("absent")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([view], text=text)

    decision = run.decisions[0]
    assert decision.status == "supported"
    assert decision.verified_by == "money_evidence_policy"
    assert decision.money_evidence is not None
    assert decision.money_evidence["period"] == "per_semester"
    assert router.calls == []


def test_sibling_currency_source_also_verifies(registry) -> None:
    text, view = _doc301_shape()
    view = replace(view, currency_source="sibling:fee.currency")
    router = RecordingRouter("absent")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([view], text=text)

    assert run.decisions[0].verified_by == "money_evidence_policy"
    assert router.calls == []


def test_non_money_predicate_is_never_deterministically_supported(registry) -> None:
    text, view = _doc301_shape()
    view = replace(view, predicate="seats.intake", quote="Intake 20", value=20)
    router = RecordingRouter("supported")
    verifier = _verifier(registry, router)

    run = verifier.verify_claims([view], text=text)

    assert run.decisions[0].verified_by != "money_evidence_policy"
    assert len(router.calls) == 1


def test_parse_period_vocabulary() -> None:
    assert parse_period("per semester") == "per_semester"
    assert parse_period("semester") == "per_semester"
    assert parse_period("per year") == "per_year"
    assert parse_period("year") == "per_year"
    assert parse_period("INR 500 monthly") == "per_month"
    assert parse_period("no period here") is None


def test_money_evidence_verdict_requires_text() -> None:
    _, view = _doc301_shape()
    assert money_evidence_verdict(view, None, text="") is None


def test_v8_prompts_carry_the_money_evidence_window_carve_out() -> None:
    """The v7 contradiction is fixed at the top rules in BOTH passes: the
    derivation evidence fields are evidence even outside the quote window."""
    marker = (
        "derivation evidence fields (currency_source/token/span, period_source) "
        "are evidence even outside the quote window"
    )
    for name in ("verify", "verify_repair"):
        prompt = load_prompt(name, "v8")
        flattened = " ".join(prompt.text.split()).lower()
        assert " ".join(marker.split()).lower() in flattened, f"{name}@v8 missing carve-out"
        # The carve-out must appear in the top framing (the opening
        # SOURCE WINDOW description), not only buried in the money section.
        assert flattened.index("derivation evidence fields") < 1200
    # v7 stays loadable for replaying historical runs.
    assert load_prompt("verify", "v7").version == "v7"
    assert load_prompt("verify_repair", "v7").version == "v7"
