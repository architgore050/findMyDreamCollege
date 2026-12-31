"""exam.state binding + exam.scope canonical-term guards (derivation v17).

Measured failures: ``exam.state`` claims minted from a state token inside
an institution name/address alone (council-adjective shape, claim 2753 —
its twin 2758 got the opposite verdict), and ``exam.scope`` values that
were institution names, never scope terms (claim 2117; 28/28 live values).
Both abstain coded at extraction now; the scope vocabulary is registry
data (``value_terms``) and the verifier backstops it for legacy claims.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

import pytest

from fmd.extract.schemas import ExamNotification, ExtractedField
from fmd.extract.validate import DERIVATION_VERSION, validate_document
from fmd.verify.policy import VerifyPolicy
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView
from fmd.verify.verifier import Verifier

OBSERVED = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)
KEY_RE = re.compile(r'"key":\s*"([^"]+)"')


def field(quote: str | None, *, confidence: float = 0.9) -> ExtractedField:
    return ExtractedField(quote=quote, confidence=confidence)


def notification(**overrides: Any) -> ExamNotification:
    values: dict[str, Any] = {
        "exam_name": field("MHT-CET (PCB) 2027"),
        "cycle_year": field("2027"),
        "scope": None,
        "state": None,
        "registration_opens": None,
        "registration_closes": None,
        "exam_date": None,
        "sitting_dates": None,
        "requires_travel": None,
        "fee_amount": None,
    }
    values.update(overrides)
    return ExamNotification(**values)


def validate(document: ExamNotification, text: str, registry: Any = None):
    return validate_document(
        document,
        text,
        extraction_id=3,
        entity_id=9,
        observed_at=OBSERVED,
        predicate_rules=getattr(registry, "predicates", None),
    )


# ----------------------------------------------------------------- exam.scope


def test_scope_institution_name_rejects_coded(registry) -> None:
    """2117 shape: the scope value is an institution name, not a term."""
    text = "XYZ University of Health Sciences\nMHT-CET (PCB) 2027\n"
    document = notification(scope=field("XYZ University of Health Sciences"))

    result = validate(document, text, registry)

    assert not any(c.predicate == "exam.scope" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.scope"]
    assert len(rejections) == 1
    assert rejections[0].guard == "exam_scope_value_not_canonical"


@pytest.mark.parametrize(
    ("quote", "text"),
    [
        ("State level", "State level entrance examination 2027\nMHT-CET (PCB) 2027\n"),
        ("National", "National level entrance examination 2027\nXYZ Entrance 2027\n"),
        ("University level", "University level admission notice 2027\nXYZ Entrance 2027\n"),
    ],
)
def test_scope_canonical_terms_pass(registry, quote: str, text: str) -> None:
    document = notification(scope=field(quote))

    result = validate(document, text, registry)

    scopes = [c for c in result.claims if c.predicate == "exam.scope"]
    assert len(scopes) == 1
    assert not any(r.predicate == "exam.scope" for r in result.rejections)


class _SupportedRouter:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def call(self, purpose, schema, system, user, input_ref):
        keys = KEY_RE.findall(user)
        self.calls.append({"user": user, "keys": keys})
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {"key": key, "verdict": "supported", "reason": "scripted"} for key in keys
                ]
            }
        )


def _scope_claim(value: Any, text: str) -> ClaimView:
    start = text.index("XYZ University of Health Sciences")
    return ClaimView(
        key="k1",
        predicate="exam.scope",
        quote="XYZ University of Health Sciences",
        char_start=start,
        char_end=start + len("XYZ University of Health Sciences"),
        claim_id=1,
        value=value,
    )


def test_scope_verifier_guard_rejects_institution_name_value(registry) -> None:
    """Legacy live shape: the verifier backstop rejects even a supported."""
    text = "XYZ University of Health Sciences\nMHT-CET (PCB) 2027\n"
    claim = _scope_claim("XYZ University of Health Sciences", text)
    verifier = Verifier(
        _SupportedRouter(),
        policy=VerifyPolicy(window_chars=1200, bundle_fields=8, max_claims_per_run=500),
        predicates=registry.predicates,
    )

    run = verifier.verify_claims([claim], text=text)

    assert run.decisions[0].status == "rejected"
    assert run.decisions[0].reason == "scope_value_not_canonical:exam.scope"


def test_scope_verifier_guard_passes_canonical_value(registry) -> None:
    text = "State level entrance examination 2027\n"
    claim = ClaimView(
        key="k1",
        predicate="exam.scope",
        quote="State level",
        char_start=0,
        char_end=len("State level"),
        claim_id=1,
        value="State level",
    )
    verifier = Verifier(
        _SupportedRouter(),
        policy=VerifyPolicy(window_chars=1200, bundle_fields=8, max_claims_per_run=500),
        predicates=registry.predicates,
    )

    run = verifier.verify_claims([claim], text=text)

    assert run.decisions[0].status == "supported"


# ----------------------------------------------------------------- exam.state


def test_state_header_bound_passes_and_stamps(registry) -> None:
    """Genuine header shape: `<State> State Common Entrance Test Cell`."""
    text = "Maharashtra State Common Entrance Test Cell\nMHT-CET (PCB) 2027\n"
    document = notification(state=field("Maharashtra"))

    result = validate(document, text, registry)

    states = [c for c in result.claims if c.predicate == "exam.state"]
    assert len(states) == 1
    assert states[0].qualifier["exam_state_guard"] == "passed"
    assert DERIVATION_VERSION == "18"


def test_state_council_adjective_only_abstains_coded() -> None:
    """2753 shape: the state token lives in a council name; no exam wording
    binds it within ±200 (long filler keeps any exam line out of reach)."""
    filler = (
        "Admissions to allied health courses are invited for the coming "
        "academic session at affiliated colleges across the region. "
        "Prospectus and application details are available with the "
        "council office during working hours on all working days. "
    )
    text = (
        "Maharashtra State Council of Paramedical Education\n" + filler * 2 + "MHT-CET (PCB) 2027\n"
    )
    document = notification(
        state=ExtractedField(
            quote="Maharashtra",
            context="Maharashtra State Council of Paramedical Education",
            confidence=0.9,
        )
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].guard == "exam_state_unbound"
    evidence = rejections[0].guard_evidence
    assert evidence is not None
    assert any(item.startswith("binding:") for item in evidence["searched_for"])


def test_state_non_exam_document_abstains() -> None:
    """Doc156 family: recruitment notice, state token in the institution
    line only — no exam exists for the state to bind to."""
    text = (
        "Guest Faculty Recruitment Notice\n"
        "Maharashtra State Council Education Board office, Pune invites "
        "applications for guest faculty positions in allied subjects.\n"
    )
    document = notification(
        exam_name=None,
        state=ExtractedField(
            quote="Maharashtra",
            context="Maharashtra State Council Education Board office, Pune",
            confidence=0.9,
        ),
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].guard in {"exam_state_unbound", "non_exam_document"}


def test_state_board_over_entrance_notice_abstains_without_binding_phrase() -> None:
    """Derivation v17 (verify-phase2 Fix 3): `U.P. Technical Education
    Board` heading a separate "XYZ Entrance 2027" line prints NO shared
    binding phrase — proximity to an exam word no longer binds, so the
    claim abstains coded instead of passing on the v16 proximity family."""
    text = "U.P. Technical Education Board\nXYZ Entrance 2027\n"
    document = notification(
        exam_name=field("XYZ Entrance 2027"),
        state=ExtractedField(quote="U.P.", context="u.p. technical board", confidence=0.9),
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].guard == "exam_state_unbound"
