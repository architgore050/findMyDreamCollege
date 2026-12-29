"""Forced-verdict schema for the second pass.

There is no ``value`` field anywhere in this schema, by construction: the
verifier may return a verdict, a required non-empty ``reason`` and an optional
verbatim ``corrected_quote``. ``extra="forbid"`` makes a model that tries to
emit a value fail schema validation rather than leak one into the pipeline.

The ``reason`` is required (verify-phase2 Fix 1, prompt v10 / policy v8): a
supported verdict with no stated reason carries no reconstructable rationale,
and the drain used to re-judge the same reasonless judgement forever (411/832
in-window judgements in the drained13 analysis). Guided decoding now forces
the field; the verifier's null-reason -> unverified guard stays as a backstop
for any non-guided path that still produces an empty reason.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FieldJudgement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    verdict: Literal["supported", "contradicted", "absent", "wrong_field"]
    corrected_quote: str | None = None
    #: Required, non-blank: every verdict (both passes share this schema)
    #: must state in a short phrase the deciding evidence in the window.
    reason: str = Field(min_length=1)

    @field_validator("reason")
    @classmethod
    def _reason_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reason must be non-empty (quote the deciding evidence)")
        return value


class VerdictBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    judgements: list[FieldJudgement] = Field(default_factory=list)
