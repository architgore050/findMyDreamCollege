"""Verify-phase2 Fix 3: exam.state binding wording (prompt v10 + derivation v17).

Measured false-accepts (drained13 claims 1399/1465): ``exam.state =
"Rajasthan"`` supported because the token sits inside "Rajasthan
University of Health Sciences" over a RUHS CUET counselling notice — an
institution-name token, no wording binding the state to the exam. Both
layers reject coded now: extraction abstains ``exam_state_unbound`` and
the verifier backstops unstamped legacy claims with the same coded
reason, sharing ONE phrase vocabulary (``EXAM_STATE_BINDING_PHRASES``,
mirrored verbatim in both v10 prompts).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from fmd.extract.schemas import ExamNotification, ExtractedField
from fmd.extract.validate import (
    DERIVATION_VERSION,
    EXAM_STATE_BINDING_PHRASES,
    validate_document,
)
from fmd.verify.policy import VerifyPolicy
from fmd.verify.prompts import load_prompt
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView
from fmd.verify.verifier import Verifier

OBSERVED = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
KEY_RE = re.compile(r'"key":\s*"([^"]+)"')

# Claim 1399 shape (drained13): institution name + address + counselling
# notice below. No binding phrase appears anywhere in the ±200 window.
TEXT_1399 = (
    "Rajasthan University of Health Sciences\n"
    "Sector-18, KumbhaMarg, Pratap Nagar, Sanganer, Jaipur-302033\n"
    "Ph.:0141-2795527, Website: www.ruhsraj.org, Email: entranceruhs@yahoo.com\n"
    "NOTIFICATION-03\n"
    "RUHS CUET Counselling (2nd Round)-2025-26\n"
    "(For Nursing, Paramedical, Pharmcy and B.P.T. UG Courses)\n"
)

# Claim 1465 shape: same institution letterhead over an admission notice.
TEXT_1465 = (
    "Rajasthan University of Health Sciences\n"
    "Sector-18, KumbhaMarg, Pratap Nagar, Sanganer, Jaipur-302033\n"
    "Ph.:0141-2795527, Website: www.ruhsraj.org, Email: entrance@ruhsraj.org\n"
    "College Level Admission Process for Post Basic B.Sc. Nursing Courses-2026\n"
)

# Genuine doc45-style shape: the state token IS the exam authority's name.
TEXT_DOC45 = "Maharashtra State Common Entrance Test Cell\nMHT-CET (PCB) 2027\n"


def field(quote: str | None, *, confidence: float = 0.9) -> ExtractedField:
    return ExtractedField(quote=quote, confidence=confidence)


def notification(**overrides: Any) -> ExamNotification:
    values: dict[str, Any] = {
        "exam_name": field("RUHS CUET Counselling (2nd Round)-2025-26"),
        "cycle_year": field("2025"),
        "scope": None,
        "state": field("Rajasthan"),
        "registration_opens": None,
        "registration_closes": None,
        "exam_date": None,
        "sitting_dates": None,
        "requires_travel": None,
        "fee_amount": None,
    }
    values.update(overrides)
    return ExamNotification(**values)


def _validate(document: ExamNotification, text: str):
    return validate_document(document, text, extraction_id=3, entity_id=9, observed_at=OBSERVED)


def test_derivation_version_is_18() -> None:
    assert DERIVATION_VERSION == "18"


def test_claim_1399_shape_abstains_coded_at_extraction() -> None:
    result = _validate(notification(), TEXT_1399)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].guard == "exam_state_unbound"
    evidence = rejections[0].guard_evidence
    assert evidence is not None
    searched = evidence["searched_for"]
    assert "binding_phrase:<state> entrance" in searched
    assert "binding_phrase:state-level examination" in searched
    assert "neighbourhood_chars:200" in searched


def test_claim_1465_shape_abstains_coded_at_extraction() -> None:
    document = notification(
        exam_name=field("College Level Admission Process for Post Basic B.Sc. Nursing Courses-2026")
    )
    result = _validate(document, TEXT_1465)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].guard == "exam_state_unbound"


def test_doc45_style_state_as_exam_authority_passes() -> None:
    document = notification(
        exam_name=field("MHT-CET (PCB) 2027"),
        state=field("Maharashtra"),
    )
    result = _validate(document, TEXT_DOC45)

    states = [c for c in result.claims if c.predicate == "exam.state"]
    assert len(states) == 1
    assert states[0].value == "Maharashtra"
    assert states[0].qualifier["exam_state_guard"] == "passed"
    assert not any(r.predicate == "exam.state" for r in result.rejections)


def test_conducted_by_state_phrase_passes() -> None:
    text = "State-level examination 2027 conducted by Maharashtra.\nXYZ Entrance Test 2027\n"
    document = notification(
        exam_name=field("XYZ Entrance Test 2027"),
        state=field("Maharashtra"),
    )
    result = _validate(document, text)

    states = [c for c in result.claims if c.predicate == "exam.state"]
    assert len(states) == 1
    assert states[0].qualifier["exam_state_guard"] == "passed"


# ------------------------------------------------------------- verifier layer


class _ScriptedRouter:
    def __init__(self, verdict: str, *, reason: str = "scripted") -> None:
        self.verdict = verdict
        self.reason = reason

    def call(self, purpose, schema, system, user, input_ref):
        keys = KEY_RE.findall(user)
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {"key": key, "verdict": self.verdict, "reason": self.reason} for key in keys
                ]
            }
        )


def _state_view(text: str, *, guard_passed: bool = False) -> ClaimView:
    start = text.index("Rajasthan") if "Rajasthan" in text else text.index("Maharashtra")
    value = "Rajasthan" if "Rajasthan" in text else "Maharashtra"
    return ClaimView(
        key="k1",
        predicate="exam.state",
        quote=value,
        char_start=start,
        char_end=start + len(value),
        claim_id=1399,
        value=value,
        exam_state_guard_passed=guard_passed,
    )


def _verifier(router: Any, registry: Any) -> Verifier:
    return Verifier(
        router,
        policy=VerifyPolicy(window_chars=1200, bundle_fields=8, max_claims_per_run=500),
        predicates=registry.predicates,
    )


def test_verifier_backstop_rejects_1399_shape_despite_supported_verdict(registry) -> None:
    """Legacy unstamped claim: even a scripted `supported` verdict rejects
    coded when the window prints no binding phrase."""
    verifier = _verifier(_ScriptedRouter("supported"), registry)
    run = verifier.verify_claims([_state_view(TEXT_1399)], text=TEXT_1399)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.reason == "exam_state_unbound:exam.state"


def test_verifier_backstop_passes_genuine_binding_window(registry) -> None:
    verifier = _verifier(_ScriptedRouter("supported"), registry)
    run = verifier.verify_claims([_state_view(TEXT_DOC45)], text=TEXT_DOC45)

    assert run.decisions[0].status == "supported"


def test_verifier_guard_stamped_claim_keeps_extraction_authority(registry) -> None:
    """A guard-stamped claim is the extraction guard's authority: the
    verifier backstop never re-judges it (stamp present -> supported)."""
    verifier = _verifier(_ScriptedRouter("supported"), registry)
    view = _state_view(TEXT_1399, guard_passed=True)
    run = verifier.verify_claims([view], text=TEXT_1399)

    assert run.decisions[0].status == "supported"


def test_counselling_title_as_exam_name_rejects_in_verifier(registry) -> None:
    """exam.name quoted from a counselling round title (no exam named)
    rejects: the scripted absent verdict naming the counselling shape
    persists rejected, and both v10 prompts carry the rule."""
    text = "XYZ Counselling (3rd Round) 2026\nSchedule of counselling rounds\n"
    quote = "XYZ Counselling (3rd Round) 2026"
    view = ClaimView(
        key="k1",
        predicate="exam.name",
        quote=quote,
        char_start=0,
        char_end=len(quote),
        claim_id=7,
        value="XYZ Counselling (3rd Round) 2026",
    )
    verifier = _verifier(
        _ScriptedRouter("absent", reason="counselling round title, not an exam name"),
        registry,
    )
    run = verifier.verify_claims([view], text=text)

    decision = run.decisions[0]
    assert decision.status == "rejected"
    assert decision.verdict == "absent"
    for name in ("verify", "verify_repair"):
        prompt_text = " ".join(load_prompt(name, "v10").text.lower().split())
        assert "counselling schedule/title is not an exam name" in prompt_text, name


def test_binding_vocabulary_parity_between_guard_and_prompts() -> None:
    """One shared vocabulary: every phrase the guard searches appears
    verbatim in BOTH v10 prompts (the prompt mirrors the guard's list)."""
    for name in ("verify", "verify_repair"):
        prompt_text = " ".join(load_prompt(name, "v10").text.lower().split())
        for phrase in EXAM_STATE_BINDING_PHRASES:
            assert phrase.lower() in prompt_text, (name, phrase)
        assert "institution" in prompt_text and "not binding" in prompt_text, name
