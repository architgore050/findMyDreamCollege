"""Exact AISHE-code join: accreditation record -> entity (migration 0016).

A NAAC Standing Committee results PDF prints the institution's AISHE code
beside its grade. The UGC inventory persists the same code on
``entities.aishe_code``, so the code is an exact join key between a grade claim
and the institution it accredits.

This module is deliberately exact-only (invariant 12):

* the printed code is normalised to the canonical ``<letter>-<digits>`` form
  (``u 0523`` -> ``U-0523``); a span with no code, or with several, is not a key;
* a key that matches no entity stays UNKNOWN: nothing is re-attributed and the
  join record says ``unmatched``;
* a key that matches several entities is ``ambiguous``: the candidates are
  recorded and NO entity is chosen;
* only a key that matches exactly one entity re-attributes claims.

A near code is not a code and a similar institution name is not a match: this
pass never looks at names.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from fmd.db.repositories import ClaimCreate
from fmd.identifiers import find_aishe_codes, normalise_aishe_code

#: ``matched`` is the only status that changes attribution. ``unmatched`` is
#: UNKNOWN (no entity claimed), ``ambiguous`` is several entities (no guess),
#: ``invalid_code`` is a quote that is not a code, ``no_code`` is no AISHE
#: claim at all.
AisheJoinStatus = Literal["matched", "unmatched", "ambiguous", "invalid_code", "no_code"]

#: The predicate the join reads. It is the only input: the join never parses the
#: institution name.
AISHE_PREDICATE = "accreditation.aishe_code"

EntityLookup = Callable[[str], Sequence[int]]


@dataclass(frozen=True)
class AisheJoin:
    """One document's AISHE join decision and its provenance.

    ``snapshot_id``/``document_id`` locate the evidence, ``char_start``/
    ``char_end``/``quote`` locate the printed code inside the extraction text,
    and ``entity_id`` is set only when the join is exact and unique.
    """

    status: AisheJoinStatus
    snapshot_id: int
    document_id: int | None = None
    printed: str | None = None
    code: str | None = None
    codes: tuple[str, ...] = ()
    entity_id: int | None = None
    candidate_entity_ids: tuple[int, ...] = ()
    previous_entity_ids: tuple[int, ...] = ()
    char_start: int | None = None
    char_end: int | None = None
    quote: str | None = None
    code_claims: int = 0
    unparsed: tuple[str, ...] = field(default_factory=tuple)

    @property
    def changed(self) -> bool:
        """Did the join move claims off the entity the document was planned for?"""
        return (
            self.status == "matched"
            and self.entity_id is not None
            and any(previous != self.entity_id for previous in self.previous_entity_ids)
        )

    def as_structure(self) -> dict[str, Any]:
        """The full record written to ``extractions.structure_json``."""
        return {
            "status": self.status,
            "aishe_code": self.code,
            "printed": self.printed,
            "codes": list(self.codes),
            "snapshot_id": self.snapshot_id,
            "document_id": self.document_id,
            "entity_id": self.entity_id,
            "candidate_entity_ids": list(self.candidate_entity_ids),
            "previous_entity_ids": list(self.previous_entity_ids),
            "changed": self.changed,
            "span": (
                None
                if self.char_start is None
                else {
                    "char_start": self.char_start,
                    "char_end": self.char_end,
                    "quote": self.quote,
                }
            ),
            "code_claims": self.code_claims,
            "unparsed": list(self.unparsed),
        }

    def as_qualifier(self) -> dict[str, Any]:
        """The compact record attached to a claim's ``qualifier_json``.

        It repeats the provenance that makes the attribution auditable:
        which snapshot/document the code came from and which span printed it.
        """
        return {
            "status": self.status,
            "aishe_code": self.code,
            "entity_id": self.entity_id,
            "candidate_entity_ids": list(self.candidate_entity_ids),
            "snapshot_id": self.snapshot_id,
            "document_id": self.document_id,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }


def _blank(snapshot_id: int, document_id: int | None) -> AisheJoin:
    return AisheJoin(status="no_code", snapshot_id=snapshot_id, document_id=document_id)


def resolve_aishe_join(
    claims: Sequence[ClaimCreate],
    *,
    lookup: EntityLookup,
    snapshot_id: int,
    document_id: int | None = None,
) -> AisheJoin:
    """Resolve the AISHE claim(s) of one extraction against ``lookup``.

    ``lookup`` receives the canonical code and returns the matching entity ids.
    It is the repository's exact, normalised query -- never a name search.
    """
    code_claims = [claim for claim in claims if claim.predicate == AISHE_PREDICATE]
    if not code_claims:
        return _blank(snapshot_id, document_id)

    previous = tuple(sorted({int(claim.entity_id) for claim in code_claims}))
    printed: list[str] = []
    valid: list[tuple[str, ClaimCreate]] = []
    unparsed: list[str] = []
    for claim in code_claims:
        text = str(claim.value if claim.value is not None else claim.quote)
        # The span is what the document printed; the value is what was derived
        # from it. They must agree on exactly one code: a span printing two
        # codes identifies no single institution, and a value that disagrees
        # with its span is not evidence.
        quote_codes = find_aishe_codes(claim.quote)
        value_code = normalise_aishe_code(text)
        if len(quote_codes) == 1 and value_code == quote_codes[0]:
            valid.append((quote_codes[0], claim))
        else:
            unparsed.append(text)
        printed.append(text)

    primary = valid[0][1] if valid else code_claims[0]
    span = {
        "char_start": int(primary.char_start),
        "char_end": int(primary.char_end),
        "quote": primary.quote,
    }
    distinct = tuple(sorted({code for code, _ in valid}))

    def record(status: AisheJoinStatus, **updates: Any) -> AisheJoin:
        base = AisheJoin(
            status=status,
            snapshot_id=snapshot_id,
            document_id=document_id,
            printed=printed[0] if printed else None,
            code=distinct[0] if len(distinct) == 1 else None,
            codes=distinct,
            previous_entity_ids=previous,
            code_claims=len(code_claims),
            unparsed=tuple(unparsed),
            **span,
        )
        return replace(base, **updates)

    if not distinct:
        return record("invalid_code")
    if len(distinct) > 1:
        # Two different printed codes in one document: it describes more than
        # one institution, so neither code identifies "the" entity.
        return record("ambiguous")
    code = distinct[0]
    candidates = tuple(sorted({int(entity) for entity in lookup(code)}))
    if not candidates:
        return record("unmatched")
    if len(candidates) > 1:
        return record("ambiguous", candidate_entity_ids=candidates)
    return record("matched", entity_id=candidates[0], candidate_entity_ids=candidates)


def apply_aishe_join(claims: Sequence[ClaimCreate], join: AisheJoin) -> list[ClaimCreate]:
    """Attach the join record, re-attributing claims only when it is exact.

    A matched join moves every claim of the extraction to the joined entity:
    one document is one accreditation record (the prompt extracts ONE record),
    and an exact identifier outranks the name-based plan-time attribution.
    Unmatched/ambiguous/invalid joins never move a claim; only the AISHE claim
    itself carries the record so the failure is visible where it happened.
    """
    joined: list[ClaimCreate] = []
    for claim in claims:
        qualifier = dict(claim.qualifier or {})
        if join.status == "matched":
            qualifier["aishe_join"] = join.as_qualifier()
            joined.append(
                claim.model_copy(update={"entity_id": join.entity_id, "qualifier": qualifier})
            )
            continue
        if claim.predicate == AISHE_PREDICATE:
            qualifier["aishe_join"] = join.as_qualifier()
            claim = claim.model_copy(update={"qualifier": qualifier})
        joined.append(claim)
    return joined


__all__ = [
    "AISHE_PREDICATE",
    "AisheJoin",
    "AisheJoinStatus",
    "EntityLookup",
    "apply_aishe_join",
    "normalise_aishe_code",
    "resolve_aishe_join",
]
