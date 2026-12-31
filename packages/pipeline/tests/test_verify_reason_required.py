"""Verify-phase2 Fix 1: the verifier reason is required (prompt v11, policy v9).

Root cause (drained13 analysis): the guided schema left ``reason`` optional
while the verifier persisted reasonless supported verdicts as unverified, so
411/832 in-window judgements stranded and deterministic re-judgement
reproduced the same reasonless verdict forever. The schema now requires a
non-blank reason in BOTH passes (one shared schema); the null-reason ->
unverified guard stays as the backstop for non-guided/fake paths.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fmd.verify.policy import VerifyPolicy
from fmd.verify.prompts import load_prompt
from fmd.verify.schemas import FieldJudgement, VerdictBundle
from fmd.verify.types import ClaimView
from fmd.verify.verifier import Verifier


def test_schema_rejects_missing_null_empty_and_blank_reason() -> None:
    for payload in (
        {"key": "k1", "verdict": "supported"},
        {"key": "k1", "verdict": "supported", "reason": None},
        {"key": "k1", "verdict": "supported", "reason": ""},
        {"key": "k1", "verdict": "supported", "reason": "   "},
        {"key": "k1", "verdict": "absent", "reason": None},
        {"key": "k1", "verdict": "wrong_field"},
    ):
        with pytest.raises(ValidationError):
            FieldJudgement.model_validate(payload)
        with pytest.raises(ValidationError):
            VerdictBundle.model_validate({"judgements": [payload]})


def test_schema_accepts_a_judgement_with_reason() -> None:
    judgement = FieldJudgement.model_validate(
        {"key": "k1", "verdict": "supported", "reason": "the row prints Intake 20"}
    )
    assert judgement.reason == "the row prints Intake 20"


class _ReasonRouter:
    """Guided-shaped router: validates through the real schema."""

    def call(self, purpose, schema, system, user, input_ref):
        import re

        keys = re.findall(r'"key":\s*"([^"]+)"', user)
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {"key": key, "verdict": "supported", "reason": "window prints the intake"}
                    for key in keys
                ]
            }
        )


class _BypassRouter:
    """Non-guided fake: builds judgements bypassing validation (empty reason)."""

    def call(self, purpose, schema, system, user, input_ref):
        import re

        keys = re.findall(r'"key":\s*"([^"]+)"', user)
        return VerdictBundle.model_construct(
            judgements=[
                FieldJudgement.model_construct(
                    key=key, verdict="supported", corrected_quote=None, reason=""
                )
                for key in keys
            ]
        )


class _RecordingClaims:
    def __init__(self) -> None:
        self.writes: list[tuple[int, object]] = []

    def record_verification(self, claim_id: int, verification: object) -> None:
        self.writes.append((claim_id, verification))


def _claim() -> ClaimView:
    return ClaimView(
        key="k1",
        predicate="seats.intake",
        quote="Intake 20",
        char_start=0,
        char_end=9,
        claim_id=1,
        value=20,
    )


def _policy() -> VerifyPolicy:
    return VerifyPolicy(window_chars=1200, bundle_fields=8, max_claims_per_run=500)


def test_supported_with_reason_persists_supported() -> None:
    claims = _RecordingClaims()
    verifier = Verifier(_ReasonRouter(), claims=claims, policy=_policy())

    run = verifier.verify_claims([_claim()], text="Intake 20")

    assert run.decisions[0].status == "supported"
    assert run.decisions[0].rationale == "window prints the intake"
    assert claims.writes[0][1].status == "supported"  # type: ignore[attr-defined]


def test_empty_reason_fake_still_lands_unverified_backstop() -> None:
    """Schema enforcement should make the guard unreachable via guided paths;
    a fake/non-guided empty reason must still persist unverified, never
    supported with a fabricated rationale."""
    claims = _RecordingClaims()
    verifier = Verifier(_BypassRouter(), claims=claims, policy=_policy())

    run = verifier.verify_claims([_claim()], text="Intake 20")

    decision = run.decisions[0]
    assert decision.status == "unverified"
    assert decision.reason == "supported_missing_reason"
    assert decision.rationale is None
    assert claims.writes[0][1].status == "unverified"  # type: ignore[attr-defined]


def test_prompt_v11_reason_rule_pinned_in_both_passes() -> None:
    for name in ("verify", "verify_repair"):
        assert load_prompt(name).version == "v11"
        text = " ".join(load_prompt(name, "v11").text.lower().split())
        assert "always return a short reason" in text, name
        assert "quoting the deciding evidence" in text, name
        assert "non-empty" in text, name
    # v9 files are kept (prompt history is append-only).
    assert load_prompt("verify", "v9").version == "v9"
    assert load_prompt("verify_repair", "v9").version == "v9"


def test_registry_policy_is_v9_with_prompt_v11(registry) -> None:
    policy = VerifyPolicy.load(registry.models)
    assert policy is not None
    assert policy.policy_version == "v9"
    assert policy.prompt_version == "v11"
