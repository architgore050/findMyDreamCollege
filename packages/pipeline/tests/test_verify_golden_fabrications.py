"""Golden verify fabrication set (verify-phase1 Fix 6, offline).

``data/golden/verify_fabrications.jsonl`` seeds the labelled fabrication
shapes from the verify deep analysis (claims 1389/2117/2228/2253-family,
2286, 2308, 2397/2432, 2500, 2622, 2753). Texts are synthetic minimal
excerpts written for the shapes — never copied corpus text.

Deterministic rows are adjudicated by the guards/policies themselves
(the scripted router says ``supported`` and must be overridden or never
called). LLM rows are adjudicated by a scripted router returning the
labelled verdict: they prove the plumbing (guards do not override, the
verdict persists as labelled), NOT live-model efficacy — that is proven
at the next extract/verify runs against the real model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from fmd.verify.policy import VerifyPolicy
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView
from fmd.verify.verifier import Verifier

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = REPO_ROOT / "data" / "golden" / "verify_fabrications.jsonl"
KEY_RE = re.compile(r'"key":\s*"([^"]+)"')

EXPECTED_SHAPES = {
    "range-endpoint-wrong",
    "range-endpoint-correct",
    "sitting-prose-string",
    "sitting-iso-list",
    "footer-as-affiliation",
    "publisher-as-affiliation",
    "garbled-body-fragment",
    "scrutiny-as-registration",
    "scrutiny-as-registration-hindi",
    "state-name-inference",
    "scope-institution-name",
    "aggregate-semester-sum",
    "printed-total-correct",
    "reporting-date-as-cycle",
    "dd-as-exam-fee",
}


def _load_rows() -> list[dict[str, Any]]:
    rows = []
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


class LabelledRouter:
    """Returns the scripted verdict per claim key; records every call."""

    def __init__(self, verdicts: dict[str, str]) -> None:
        self.verdicts = verdicts
        self.calls: list[dict[str, Any]] = []

    def call(self, purpose, schema, system, user, input_ref):
        keys = KEY_RE.findall(user)
        self.calls.append({"keys": keys, "input_ref": input_ref})
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {
                        "key": key,
                        "verdict": self.verdicts[key],
                        "reason": "scripted golden verdict",
                    }
                    for key in keys
                ]
            }
        )


def _verifier(router: Any, registry: Any) -> Verifier:
    return Verifier(
        router,
        policy=VerifyPolicy(window_chars=1200, bundle_fields=8, max_claims_per_run=500),
        predicates=registry.predicates,
    )


def test_golden_set_covers_every_documented_shape() -> None:
    rows = _load_rows()

    assert {row["shape"] for row in rows} == EXPECTED_SHAPES
    assert len(rows) == len(EXPECTED_SHAPES)
    for row in rows:
        assert row["quote"] in row["text"], row["id"]
        assert row["text"].count(row["quote"]) == 1, row["id"]
        assert row["expected_status"] in {"supported", "rejected"}
        assert row["adjudication"] in {"deterministic", "llm"}


@pytest.mark.parametrize("row", _load_rows(), ids=lambda row: row["id"])
def test_golden_case_adjudicates_as_labelled(registry, row: dict[str, Any]) -> None:
    text = row["text"]
    start = text.index(row["quote"])
    claim = ClaimView(
        key=row["id"],
        predicate=row["predicate"],
        quote=row["quote"],
        char_start=start,
        char_end=start + len(row["quote"]),
        claim_id=1,
        value=row["value"],
    )
    router = LabelledRouter({row["id"]: row["scripted_verdict"]})

    run = _verifier(router, registry).verify_claims([claim], text=text)

    decision = run.decisions[0]
    assert decision.status == row["expected_status"], row["id"]
    if row["adjudication"] == "deterministic" and row["shape"] in {
        "range-endpoint-wrong",
        "sitting-prose-string",
    }:
        # The date policy short-circuits before any model call.
        assert decision.verified_by == "date_value_policy"
        assert router.calls == []
    if row["shape"] == "scope-institution-name":
        assert decision.reason == "scope_value_not_canonical:exam.scope"
    if row["shape"] == "aggregate-semester-sum":
        assert decision.reason == "aggregate_scope_unstated:fee.total_first_year"


def test_golden_set_membership_is_counted(registry) -> None:
    """One bundled pass over the whole set: every case accounted for."""
    rows = _load_rows()
    claims: list[ClaimView] = []
    for row in rows:
        text = row["text"]
        start = text.index(row["quote"])
        claims.append(
            ClaimView(
                key=row["id"],
                predicate=row["predicate"],
                quote=row["quote"],
                char_start=start,
                char_end=start + len(row["quote"]),
                claim_id=1,
                value=row["value"],
            )
        )
    router = LabelledRouter({row["id"]: row["scripted_verdict"] for row in rows})
    verifier = _verifier(router, registry)

    decisions = {}
    for claim, row in zip(claims, rows, strict=True):
        # Per-case text differs, so each case runs against its own page.
        run = verifier.verify_claims([claim], text=row["text"])
        decisions[claim.key] = run.decisions[0].status

    assert decisions == {row["id"]: row["expected_status"] for row in rows}
    deterministic = sum(1 for row in rows if row["adjudication"] == "deterministic")
    assert deterministic == 4  # range-endpoint, sitting shape, scope, aggregate
