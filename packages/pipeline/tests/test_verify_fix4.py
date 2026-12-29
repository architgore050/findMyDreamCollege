"""Verify-phase1 Fix 4 (offline): identical-claim dedupe, null-reason
supported verdicts, and the drain that re-judges them.

Twins 2753/2758 (same document/predicate/value, opposite verdicts) came
from duplicate proposals surviving span-keyed dedupe; a supported verdict
with no reason (30/101 v8-era records) carries no reconstructable
rationale and must persist unverified, never supported.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

from fmd.extract.chunking import dedupe_identical_claims
from fmd.verify.policy import VerifyPolicy
from fmd.verify.runner import verify_pending
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView
from fmd.verify.verifier import Verifier

KEY_RE = re.compile(r'"key":\s*"([^"]+)"')


def _ns(**overrides: Any) -> SimpleNamespace:
    base: dict[str, Any] = {
        "entity_id": 9,
        "predicate": "exam.state",
        "value": "Maharashtra",
        "confidence": 0.8,
        "qualifier": {},
        "char_start": 0,
        "char_end": 11,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


# ---------------------------------------------------------------------- dedupe


def test_identical_twins_collapse_to_highest_confidence() -> None:
    first = _ns(confidence=0.7, char_start=0)
    twin = _ns(confidence=0.95, char_start=200)

    kept, dropped = dedupe_identical_claims([first, twin])

    assert dropped == 1
    assert kept == [twin]


def test_identical_twins_keep_first_on_confidence_tie() -> None:
    first = _ns(char_start=0)
    twin = _ns(char_start=200)

    kept, dropped = dedupe_identical_claims([first, twin])

    assert dropped == 1
    assert kept == [first]


def test_same_value_in_distinct_rows_never_collapses() -> None:
    one = _ns(
        predicate="seats.intake",
        value=40,
        qualifier={"row": {"table_index": 0, "row_index": 1, "row_label": "B.Sc. MLT"}},
    )
    two = _ns(
        predicate="seats.intake",
        value=40,
        qualifier={"row": {"table_index": 0, "row_index": 2, "row_label": "B.Pharm"}},
    )

    kept, dropped = dedupe_identical_claims([one, two])

    assert dropped == 0
    assert kept == [one, two]


def test_same_value_other_entity_never_collapses() -> None:
    one = _ns(entity_id=9)
    two = _ns(entity_id=10)

    kept, dropped = dedupe_identical_claims([one, two])

    assert dropped == 0
    assert len(kept) == 2


# ------------------------------------------------------- null-reason supported


class ScriptedRouter:
    """Verdicts keyed by call order; records every call."""

    def __init__(self, judgements: list[dict[str, Any]]) -> None:
        self.judgements = judgements
        self.calls: list[dict[str, Any]] = []

    def call(self, purpose, schema, system, user, input_ref):
        keys = KEY_RE.findall(user)
        self.calls.append({"user": user, "keys": keys})
        scripted = self.judgements[min(len(self.calls) - 1, len(self.judgements) - 1)]
        reason = scripted.get("reason")
        if reason is None or not str(reason).strip():
            # Non-guided/fake path (verify-phase2 Fix 1): the guided schema
            # now rejects a null/blank reason, so a reasonless judgement can
            # only arrive by bypassing validation — exactly the shape the
            # verifier's null-reason -> unverified backstop must still catch.
            from fmd.verify.schemas import FieldJudgement

            return VerdictBundle.model_construct(
                judgements=[FieldJudgement.model_construct(key=key, **scripted) for key in keys]
            )
        return VerdictBundle.model_validate(
            {"judgements": [{"key": key, **scripted} for key in keys]}
        )


class RecordingClaims:
    def __init__(self) -> None:
        self.writes: list[tuple[int, Any]] = []

    def record_verification(self, claim_id: int, verification: Any) -> None:
        self.writes.append((claim_id, verification))


def _policy() -> VerifyPolicy:
    return VerifyPolicy(window_chars=1200, bundle_fields=8, max_claims_per_run=500)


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


def test_supported_with_null_reason_persists_unverified() -> None:
    claims = RecordingClaims()
    router = ScriptedRouter([{"verdict": "supported", "reason": None}])
    verifier = Verifier(router, claims=claims, policy=_policy())

    run = verifier.verify_claims([_claim()], text="Intake 20")

    decision = run.decisions[0]
    assert decision.status == "unverified"
    assert decision.reason == "supported_missing_reason"
    assert claims.writes[0][1].status == "unverified"
    assert claims.writes[0][1].notes["reason"] == "supported_missing_reason"
    assert claims.writes[0][1].notes["rationale"] is None


def test_supported_with_empty_reason_persists_unverified() -> None:
    router = ScriptedRouter([{"verdict": "supported", "reason": "  "}])
    verifier = Verifier(router, policy=_policy())

    run = verifier.verify_claims([_claim()], text="Intake 20")

    assert run.decisions[0].status == "unverified"


def test_supported_with_reason_still_supports() -> None:
    router = ScriptedRouter([{"verdict": "supported", "reason": "row prints it"}])
    verifier = Verifier(router, policy=_policy())

    run = verifier.verify_claims([_claim()], text="Intake 20")

    assert run.decisions[0].status == "supported"


class FakePendingClaims:
    """Minimal claims repo: one pending row whose verdict the test controls."""

    def __init__(self, row: Any) -> None:
        self.row = row
        self.writes: list[tuple[int, Any]] = []

    def list_unverified(self, limit: int = 500) -> list[Any]:
        return [self.row]

    def record_verification(self, claim_id: int, verification: Any) -> None:
        self.writes.append((claim_id, verification))
        self.row.verification_status = verification.status


class FakeExtractions:
    def get(self, extraction_id: int) -> Any:
        return SimpleNamespace(text="Intake 20")


def test_null_reason_claim_is_picked_up_by_the_drain() -> None:
    """Persisted unverified ⇒ list_unverified returns it ⇒ re-judged."""
    row = SimpleNamespace(
        id=1,
        extraction_id=5,
        predicate="seats.intake",
        quote="Intake 20",
        char_start=0,
        char_end=9,
        value=20,
        qualifier={},
        verification_status="unverified",
    )
    claims = FakePendingClaims(row)
    router = ScriptedRouter(
        [
            {"verdict": "supported", "reason": None},
            {"verdict": "supported", "reason": "the row prints the intake"},
        ]
    )
    verifier = Verifier(router, claims=claims, policy=_policy())

    first = verify_pending(claims=claims, extractions=FakeExtractions(), verifier=verifier)
    assert first.decisions[0].status == "unverified"
    assert row.verification_status == "unverified"

    # The drain's queue definition picks the still-unverified row up again;
    # the second scripted judgement carries a reason and supports it.
    second = verify_pending(claims=claims, extractions=FakeExtractions(), verifier=verifier)
    assert second.decisions[0].status == "supported"
    assert row.verification_status == "supported"
