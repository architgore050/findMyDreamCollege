"""Programme materialisation from verified claims (pure, offline).

The contract under test: numbers come only from a claim, every set attribute
cites its claim id, and an unproven name is flagged rather than merged.
"""

from __future__ import annotations

from pathlib import Path

from fmd.ingest.dedupe_audit import (
    audit,
    audit_from_run,
    classify,
    document_stem,
    is_same_document,
)
from fmd.ingest.programmes import (
    AGGREGATE_SEATS_REFUSED,
    DOCUMENT_TITLE_REFUSED,
    DUPLICATE_PROGRAMME_MERGED,
    ProgrammeMapping,
    _best_recognition_claim,
    credential_level_for,
    names_are_similar,
    normalise_programme_name,
    programme_drafts,
)

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


def claim(
    claim_id: int,
    entity_id: int,
    predicate: str,
    value,
    *,
    unit: str | None = None,
    status: str = "supported",
    method: str = "extracted",
    confidence: float = 0.9,
    document_role: str = "evidence",
    superseded_by: int | None = None,
    qualifier: dict | None = None,
    extraction_id: int | None = None,
) -> dict:
    return {
        "id": claim_id,
        "entity_id": entity_id,
        "predicate": predicate,
        "value": value,
        "unit": unit,
        "confidence": confidence,
        "method": method,
        "verification_status": status,
        "document_role": document_role,
        "superseded_by": superseded_by,
        "qualifier": qualifier,
        "extraction_id": extraction_id,
    }


def mapping() -> ProgrammeMapping:
    return ProgrammeMapping.from_params({})


def test_claims_become_one_programme_with_sourced_fields() -> None:
    claims = [
        claim(10, 1, "curriculum.programme_name", "Bachelor of Medical Laboratory Sciences(B.MLS)"),
        claim(11, 1, "curriculum.duration_months", 48, unit="months"),
        claim(12, 1, "curriculum.internship_months", 6, unit="months"),
        claim(13, 1, "seats.intake", 60, unit="count"),
        claim(14, 1, "accreditation.recognition_status", "recognised"),
    ]
    drafts, rejected = programme_drafts(claims, mapping())

    assert rejected == []
    assert len(drafts) == 1
    draft = drafts[0]
    assert draft.institution_id == 1
    assert draft.normalised_name == "bsc mls"
    assert draft.credential_level == "degree"
    assert draft.source_family == "curriculum"
    assert (draft.duration_months, draft.internship_months, draft.seats) == (48, 6.0, 60)
    assert draft.recognition_status == "recognised"
    assert draft.field_sources == {
        "curriculum.programme_name": "10",
        "curriculum.duration_months": "11",
        "curriculum.internship_months": "12",
        "seats.intake": "13",
        "accreditation.recognition_status": "14",
    }
    assert draft.needs_review is False


def test_institution_recognition_is_inherited_with_its_claim_id() -> None:
    """Institution-scoped NAAC/UGC recognition describes the institute it runs in.

    The hard filter asks whether the institute is recognised, so every
    programme of a recognised institution inherits the binary status; the
    proving claim id stays in ``field_sources`` (provenance).
    """
    claims = [
        claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
        claim(2, 1, "accreditation.institution_recognition_status", "2(f) & 12B"),
    ]
    drafts, rejected = programme_drafts(claims, mapping())

    assert rejected == []
    assert drafts[0].recognition_status == "recognised"
    assert drafts[0].field_sources["accreditation.institution_recognition_status"] == "2"
    assert drafts[0].needs_review is False


def test_institution_naac_grade_is_recognition_evidence() -> None:
    """A NAAC grade proves accreditation; a bare grade token is still a grade."""
    claims = [
        claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
        claim(2, 1, "accreditation.naac_grade", "A+", unit="grade"),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].recognition_status == "recognised"
    assert drafts[0].field_sources["accreditation.naac_grade"] == "2"


def test_institution_recognition_applies_to_every_programme_of_the_institution() -> None:
    """An institution fact has no programme qualifier, so it is never attributed away."""
    claims = [
        claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
        claim(2, 1, "seats.programme_name", "DMLT"),
        claim(3, 1, "accreditation.institution_recognition_status", "recognised"),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert len(drafts) == 2
    assert {draft.recognition_status for draft in drafts} == {"recognised"}
    for draft in drafts:
        assert draft.field_sources["accreditation.institution_recognition_status"] == "3"


def test_programme_recognition_outranks_institution_recognition() -> None:
    claims = [
        claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
        claim(2, 1, "accreditation.institution_recognition_status", "2(f)"),
        claim(3, 1, "accreditation.recognition_status", "not recognised"),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].recognition_status == "unrecognised"
    assert drafts[0].field_sources["accreditation.recognition_status"] == "3"
    assert "accreditation.institution_recognition_status" not in drafts[0].field_sources


def test_unreadable_institution_recognition_stays_unknown_and_reviewed() -> None:
    """No recognisable wording is UNKNOWN, never a positive or a zero."""
    claims = [
        claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
        claim(
            2,
            1,
            "accreditation.institution_recognition_status",
            "Established under the State Universities Act",
        ),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].recognition_status == "unknown"
    assert "recognition_value_ambiguous" in drafts[0].review_reasons
    assert "accreditation.institution_recognition_status" not in drafts[0].field_sources


def test_unreadable_newer_recognition_does_not_shadow_a_readable_older_one() -> None:
    """Recognition wording accumulates: the newest readable claim proves the field.

    Claims 4 and 5 are newer than the 2(f) claim 3 but unreadable; a
    latest-wins choice would turn a recognised institution into UNKNOWN and
    block its programmes from scoring.
    """
    claims = [
        claim(1, 7, "curriculum.programme_name", "B.Sc. MLT"),
        claim(2, 7, "accreditation.institution_recognition_status", "Section-III & 12B"),
        claim(3, 7, "accreditation.institution_recognition_status", "2(f)"),
        claim(4, 7, "accreditation.institution_recognition_status", "NAAC accredited"),
        claim(
            5,
            7,
            "accreditation.institution_recognition_status",
            "Established under the State Universities Act",
        ),
    ]
    drafts, _ = programme_drafts(claims, mapping())
    draft = drafts[0]

    assert draft.recognition_status == "recognised"
    assert draft.field_sources["accreditation.institution_recognition_status"] == "3"
    assert "recognition_value_ambiguous" not in draft.review_reasons
    assert draft.needs_review is False


def test_all_unreadable_recognition_claims_stay_unknown_and_reviewed() -> None:
    claims = [
        claim(1, 7, "curriculum.programme_name", "B.Sc. MLT"),
        claim(
            2,
            7,
            "accreditation.institution_recognition_status",
            "Established under the State Universities Act",
        ),
        claim(3, 7, "accreditation.institution_recognition_status", "NAAC accredited"),
    ]
    drafts, _ = programme_drafts(claims, mapping())
    draft = drafts[0]

    assert draft.recognition_status == "unknown"
    assert "recognition_value_ambiguous" in draft.review_reasons
    assert "accreditation.institution_recognition_status" not in draft.field_sources


def test_unreadable_programme_recognition_does_not_block_institution_recognition() -> None:
    """A pool with no readable claim contributes nothing; the next pool is tried.

    Entity 714 (drained13ac) held ``Section-III & 12B``, a NAAC A+ and a
    deemed-university status, but both its programmes materialised UNKNOWN:
    the newest programme-level claim was an unreadable NABL laboratory
    accreditation sentence, and its non-None fallback ended the walk before the
    institution pool was consulted.
    """
    claims = [
        claim(1, 714, "curriculum.programme_name", "B.Sc. MLT"),
        claim(2, 714, "accreditation.recognition_status", "NABL accredited laboratory"),
        claim(3, 714, "accreditation.institution_recognition_status", "Section-III & 12B"),
    ]
    drafts, _ = programme_drafts(claims, mapping())
    draft = drafts[0]

    assert draft.recognition_status == "recognised"
    assert draft.field_sources["accreditation.institution_recognition_status"] == "3"
    assert "recognition_value_ambiguous" not in draft.review_reasons
    assert draft.needs_review is False


def test_a_naac_grade_never_shadows_a_ugc_status() -> None:
    """A grade is quality evidence, not a recognition status.

    Claim 3 is newer and also normalises to ``recognised``, but recording it as
    the recognition status loses the UGC fact and the grade's own transform.
    The status claim wins inside the pool.
    """
    claims = [
        claim(1, 9, "curriculum.programme_name", "B.Sc. MLT"),
        claim(2, 9, "accreditation.institution_recognition_status", "2(f)"),
        claim(3, 9, "accreditation.institution_recognition_status", "A+", unit="grade"),
    ]
    drafts, _ = programme_drafts(claims, mapping())
    draft = drafts[0]

    assert draft.recognition_status == "recognised"
    assert draft.field_sources["accreditation.institution_recognition_status"] == "2"


def test_a_grade_in_a_recognition_slot_is_sourced_as_the_grade_predicate() -> None:
    """An existing grade claim is normalised to naac_grade in materialisation."""
    claims = [
        claim(1, 9, "curriculum.programme_name", "B.Sc. MLT"),
        claim(2, 9, "accreditation.institution_recognition_status", "A+", unit="grade"),
    ]
    drafts, _ = programme_drafts(claims, mapping())
    draft = drafts[0]

    assert draft.recognition_status == "recognised"
    assert draft.field_sources["accreditation.naac_grade"] == "2"
    assert "accreditation.institution_recognition_status" not in draft.field_sources


def test_all_pools_unreadable_returns_the_fallback_claim_id() -> None:
    """UNKNOWN keeps the best unreadable claim, so its id is never lost."""
    pool = [
        claim(
            2,
            7,
            "accreditation.institution_recognition_status",
            "Established under the State Universities Act",
        ),
        claim(3, 7, "accreditation.institution_recognition_status", "NAAC accredited"),
    ]

    readable, fallback = _best_recognition_claim(
        ((pool, mapping().institution_recognition_predicates),)
    )

    assert readable is None
    assert fallback["id"] == 3


def test_missing_attributes_stay_null_and_are_not_invented() -> None:
    """A programme may be only a name and an institution; nothing is backfilled."""
    drafts, _ = programme_drafts(
        [claim(1, 5, "seats.programme_name", "B.Sc. MLT")],
        mapping(),
    )
    draft = drafts[0]
    assert draft.duration_months is None
    assert draft.internship_months is None
    assert draft.seats is None
    assert draft.medium is None
    assert draft.affiliated_university_id is None
    assert draft.recognition_status == "unknown"
    assert draft.field_sources == {"seats.programme_name": "1"}


def test_unverified_or_modelled_claims_never_materialise() -> None:
    claims = [
        claim(1, 2, "curriculum.programme_name", "B.Sc. MLT", status="unverified"),
        claim(2, 2, "curriculum.programme_name", "B.Sc. MLT", method="modelled"),
        claim(3, 3, "curriculum.programme_name", "B.Sc. MLT", status="rejected"),
    ]
    drafts, rejected = programme_drafts(claims, mapping())
    assert drafts == []
    assert rejected == []


def test_navigation_documents_are_not_evidence() -> None:
    drafts, rejected = programme_drafts(
        [
            claim(
                1,
                4,
                "curriculum.programme_name",
                "B.Sc. MLT",
                document_role="navigation",
            )
        ],
        mapping(),
    )
    assert drafts == []
    assert rejected == []


def test_document_title_is_refused_instead_of_becoming_a_programme() -> None:
    """A syllabus/prospectus heading is the booklet, not the programme."""
    drafts, rejected = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "SYLLABUS FOR DMLT COURSE"),
            claim(2, 7, "curriculum.programme_name", "B.Sc(MLT) Syllabus 2018-2019"),
        ],
        mapping(),
    )
    assert drafts == []
    refusals = [entry for entry in rejected if entry.get("reason") == DOCUMENT_TITLE_REFUSED]
    assert {entry["claim_id"] for entry in refusals} == {1, 2}
    assert {entry["document_title_token"] for entry in refusals} == {"syllabus"}
    # The specific reason replaces the generic "blank name" entry.
    assert not any(entry.get("reason") == "blank_programme_name" for entry in rejected)


def test_a_programme_whose_name_says_course_is_not_a_document_title() -> None:
    drafts, rejected = programme_drafts(
        [claim(1, 7, "curriculum.programme_name", "B.Sc MLT course")], mapping()
    )
    assert [draft.normalised_name for draft in drafts] == ["b sc mlt course"]
    assert not any(entry.get("reason") == DOCUMENT_TITLE_REFUSED for entry in rejected)


def test_institution_recognition_from_a_regulator_inventory_is_inherited() -> None:
    """A UGC/NAAC directory is inventory, but it is the authority on recognition.

    The programme name is evidence; the institution's 2(f)/12(B) status is a
    row of the regulator's inventory. It is inherited by the programme with its
    claim id, because it describes the institution that runs the programme.
    """
    claims = [
        claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
        claim(
            2,
            1,
            "accreditation.institution_recognition_status",
            "2(f) & 12B",
            document_role="inventory",
        ),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert len(drafts) == 1
    assert drafts[0].recognition_status == "recognised"
    assert drafts[0].field_sources["accreditation.institution_recognition_status"] == "2"


def test_inventory_documents_still_carry_no_programme_evidence() -> None:
    """Only institution recognition is exempt from the evidence-role rule."""
    claims = [
        claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
        claim(2, 1, "seats.intake", 40, unit="count", document_role="inventory"),
        claim(3, 1, "curriculum.duration_months", 48, unit="months", document_role="inventory"),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert len(drafts) == 1
    assert drafts[0].seats is None
    assert drafts[0].duration_months is None
    assert set(drafts[0].field_sources) == {"curriculum.programme_name"}


def test_navigation_recognition_is_still_not_evidence() -> None:
    claims = [
        claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
        claim(
            2,
            1,
            "accreditation.institution_recognition_status",
            "2(f)",
            document_role="navigation",
        ),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].recognition_status == "unknown"
    assert "accreditation.institution_recognition_status" not in drafts[0].field_sources


def test_inventory_recognition_must_be_supported_and_unsuperseded() -> None:
    claims = [
        claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
        claim(
            2,
            1,
            "accreditation.institution_recognition_status",
            "2(f)",
            status="rejected",
            document_role="inventory",
        ),
        claim(
            3,
            1,
            "accreditation.institution_recognition_status",
            "12B",
            document_role="inventory",
            superseded_by=4,
        ),
        claim(
            4,
            1,
            "accreditation.institution_recognition_status",
            "2(f) & 12B",
            document_role="inventory",
        ),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].recognition_status == "recognised"
    assert drafts[0].field_sources["accreditation.institution_recognition_status"] == "4"


def test_unresolvable_institution_is_refused() -> None:
    drafts, rejected = programme_drafts(
        [claim(1, 99, "curriculum.programme_name", "B.Sc. MLT")],
        mapping(),
        resolve_institution=lambda entity_id: None,
    )
    assert drafts == []
    assert rejected == [{"claim_id": 1, "reason": "entity_unresolvable"}]


def test_er_normalisation_collapses_aliases_but_not_mlt_into_mls() -> None:
    m = mapping()
    mlt = normalise_programme_name("B.Sc. MLT", m)
    long_form = normalise_programme_name("Bachelor of Medical Laboratory Technology (BMLT)", m)
    mls = normalise_programme_name("Bachelor of Medical Laboratory Sciences(B.MLS)", m)

    assert mlt.key == long_form.key == "bsc mlt"
    assert mlt.matched_alias and long_form.matched_alias
    assert mls.key == "bsc mls"
    # Declared synonyms: the adjudicator folds them, so the similarity flag
    # (subject Jaccard 0 for mlt/mls) no longer fires for this pair.
    assert names_are_similar(mlt.key, mls.key, m) is False
    assert m.synonym_group(mlt.key) == m.synonym_group(mls.key)


# ------------------------------------------------------- credential evidence


def test_credential_comes_from_the_printed_name_not_a_default() -> None:
    """A Master's MLT is a postgraduate credential, read from "Master"."""
    drafts, _ = programme_drafts(
        [
            claim(
                1,
                7,
                "curriculum.programme_name",
                "Master of Medical Laboratory Science - Medical Biochemistry",
            )
        ],
        mapping(),
    )
    draft = drafts[0]
    assert draft.credential_level == "postgraduate"
    assert "credential_level_defaulted" not in draft.review_reasons


def test_bachelor_credential_stays_degree() -> None:
    drafts, _ = programme_drafts(
        [claim(1, 7, "curriculum.programme_name", "B.Sc. Medical Laboratory Technology")],
        mapping(),
    )
    assert drafts[0].credential_level == "degree"
    assert "credential_level_defaulted" not in drafts[0].review_reasons


def test_committed_registry_mapping_has_the_postgraduate_rule() -> None:
    """The YAML authority and the Python defaults cannot drift apart."""
    from fmd.config import load_registry

    registry = load_registry(CONFIG_DIR, env={})
    source = next(
        item
        for item in registry.sources.sources
        if getattr(item, "adapter", None) == "institution_site"
    )
    committed = ProgrammeMapping.from_source(source)
    assert committed.credential_default == "unknown"
    assert credential_level_for("Master of Medical Laboratory Science", committed) == (
        "postgraduate"
    )
    assert credential_level_for("B.Sc. Medical Laboratory Technology", committed) == "degree"
    # The synonym adjudication vocabulary is registry data too: the YAML and the
    # Python defaults cannot drift apart.
    assert committed.synonym_groups == mapping().synonym_groups
    assert committed.synonym_group("bsc mlt") == committed.synonym_group("bsc mls")
    assert committed.synonym_group("dmlt") is None
    assert committed.similar_name_subject_threshold == mapping().similar_name_subject_threshold
    assert committed.stale_fold_min_ratio == mapping().stale_fold_min_ratio == 0.75
    # The generic-token strip vocabulary is registry data in both places too.
    assert committed.generic_subject_tokens == mapping().generic_subject_tokens
    assert "medical" in committed.generic_subject_tokens


def test_unknown_credential_is_flagged_not_defaulted_to_degree() -> None:
    """No credential word ⇒ UNKNOWN + review, never a silent bachelor's."""
    drafts, _ = programme_drafts(
        [claim(1, 7, "curriculum.programme_name", "Medical Laboratory Science")],
        mapping(),
    )
    draft = drafts[0]
    assert draft.credential_level == "unknown"
    assert "credential_level_defaulted" in draft.review_reasons
    assert draft.needs_review is True


def test_similar_but_undeclared_names_stay_separate_and_flagged() -> None:
    """Not every similar pair is a synonym: only declared members merge.

    The singular/plural laboratory-science pair is now declared (and folds);
    an undeclared honours variant of the MLT credential stays separate and
    flagged — its distinctive Jaccard is 1/2 ({mlt} vs {mlt, hon}), at the
    0.5 floor.
    """
    drafts, _ = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 7, "curriculum.programme_name", "B.Sc. MLT (Hons)"),
        ],
        mapping(),
    )
    assert len(drafts) == 2
    assert all(draft.needs_review for draft in drafts)
    assert any("possible_duplicate_programme_name" in r for d in drafts for r in d.review_reasons)


def test_declared_mlt_mls_synonyms_at_one_institution_are_one_programme() -> None:
    """BMLS and B.Sc. MLT name the same bachelor's laboratory programme."""
    drafts, rejected = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 7, "seats.programme_name", "Bachelor of Medical Laboratory Sciences"),
            claim(3, 7, "seats.intake", 40, unit="count"),
        ],
        mapping(),
    )
    assert len(drafts) == 1
    draft = drafts[0]
    # Equal backing: the earlier name claim wins deterministically.
    assert draft.normalised_name == "bsc mlt"
    assert draft.seats == 40
    assert draft.needs_review is False
    merge = next(entry for entry in rejected if entry.get("reason") == DUPLICATE_PROGRAMME_MERGED)
    assert merge["name"] == "Bachelor of Medical Laboratory Sciences"
    assert merge["merged_into"] == "B.Sc. Medical Laboratory Technology"
    assert merge["claim_id"] == 2


def test_declared_lab_abbreviation_and_bare_variants_fold_to_one_programme() -> None:
    """KUHS-style spellings of the same credential are one declared group."""
    drafts, rejected = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 7, "seats.programme_name", "Medical Laboratory Technology"),
            claim(3, 7, "seats.programme_name", "B.Sc. Medical Lab Technology"),
            claim(4, 7, "seats.intake", 40, unit="count"),
        ],
        mapping(),
    )
    assert len(drafts) == 1
    assert drafts[0].normalised_name == "bsc mlt"
    assert drafts[0].seats == 40
    assert not any(
        "possible_duplicate_programme_name" in reason for reason in drafts[0].review_reasons
    )
    merges = [entry for entry in rejected if entry.get("reason") == DUPLICATE_PROGRAMME_MERGED]
    assert len(merges) == 2
    assert all(entry["synonym_group"] == "bachelor_medical_laboratory" for entry in merges)


def test_declared_singular_plural_laboratory_science_folds() -> None:
    drafts, rejected = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "Bachelor of Laboratory Science"),
            claim(2, 7, "curriculum.programme_name", "Bachelor of Laboratory Sciences"),
        ],
        mapping(),
    )
    assert len(drafts) == 1
    merges = [entry for entry in rejected if entry.get("reason") == DUPLICATE_PROGRAMME_MERGED]
    assert len(merges) == 1
    assert merges[0]["synonym_group"] == "bachelor_laboratory_science"


def test_distinct_sibling_programmes_are_not_flagged_or_folded() -> None:
    """KUHS-style siblings: MLT vs Medical Biochemistry vs Microbiology are
    three programmes (subject Jaccard <= 0.25), never duplicates."""
    drafts, rejected = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 7, "curriculum.programme_name", "B.Sc. Medical Biochemistry"),
            claim(3, 7, "curriculum.programme_name", "B.Sc. Microbiology"),
        ],
        mapping(),
    )
    assert len(drafts) == 3
    assert not any(
        "possible_duplicate_programme_name" in reason
        for draft in drafts
        for reason in draft.review_reasons
    )
    assert not any(entry.get("reason") == DUPLICATE_PROGRAMME_MERGED for entry in rejected)


def test_below_threshold_pair_is_audited_distinct_not_flagged() -> None:
    """Medical Biochemistry vs Medical Microbiology share only generic field
    words: distinctive Jaccard 0.0 < 0.5, cleared as distinct with the audit
    entry recording the distinctive value that decided it."""
    drafts, rejected = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. Medical Biochemistry"),
            claim(2, 7, "curriculum.programme_name", "B.Sc. Medical Microbiology"),
        ],
        mapping(),
    )
    assert len(drafts) == 2
    assert all(not draft.needs_review for draft in drafts)
    distinct = [entry for entry in rejected if entry.get("reason") == "distinct_programme_name"]
    assert len(distinct) == 1
    assert distinct[0]["distinctive_subject_jaccard"] == 0.0
    assert distinct[0]["similar_name_subject_threshold"] == 0.5


def test_names_are_similar_threshold_boundary() -> None:
    """Boundary at the registry floor 0.5 (inclusive), derived in config."""
    m = mapping()
    # Lab-abbreviation variant: {medical,laboratory,technology} vs
    # {medical,lab,technology} -> 2/4 = 0.5, at the floor: similar.
    assert (
        names_are_similar("b sc medical laboratory technology", "b sc medical lab technology", m)
        is True
    )
    # Distinct sibling: 1/4 = 0.25, below the floor: not similar.
    assert (
        names_are_similar("b sc medical laboratory technology", "b sc medical biochemistry", m)
        is False
    )
    # Singular/plural after the fold: 1.0.
    assert (
        names_are_similar("bachelor laboratory science", "bachelor laboratory sciences", m) is True
    )


def test_distinctive_subject_threshold_boundary() -> None:
    """Distinctive floor 0.5 (inclusive), derived from the drained13 pairs."""
    m = mapping()
    # Genuine variant at the floor: {mlt, course} vs {mlt} = 1/2 = 0.5.
    assert names_are_similar("b sc mlt course", "bsc mlt", m) is True
    # KUHS siblings: subject Jaccard was 0.5 on shared generic words, but the
    # distinctive subjects share nothing: 0.0, below the floor.
    assert (
        names_are_similar(
            "bachelor science medical biochemistry",
            "bachelor science medical microbiology",
            m,
        )
        is False
    )
    # MSc MLT specialisations: {mlt, biochemistry} vs {mlt, microbiology}
    # = 1/3 distinctive, below the floor (subject Jaccard was 0.5 via the
    # shared generic ``science``).
    assert (
        names_are_similar("master science mlt biochemistry", "master science mlt microbiology", m)
        is False
    )
    # One distinctive-empty side (the generic MLT long form) against a named
    # sibling: no shared distinctive subject, 0.0.
    assert (
        names_are_similar(
            "bachelor science medical laboratory technology",
            "bachelor science emergency medical technology b sc emt",
            m,
        )
        is False
    )


def test_joined_equality_catches_tokenisation_twins() -> None:
    """Joined-equal keys are similar even when token Jaccards see nothing:
    a glued subject token (``medicalbiochemistry``) against its spaced print
    shares no subject token, but the joined forms are identical."""
    m = mapping()
    assert names_are_similar("b sc medicalbiochemistry", "bsc medical biochemistry", m) is True
    # The measured twins: ``b sc`` vs ``bsc`` tokenisation.
    assert (
        names_are_similar("b sc optometry degree course", "bsc optometry degree course", m) is True
    )
    assert names_are_similar("b sc medical biochemistry", "bsc medical biochemistry", m) is True


def test_tokenisation_twins_fold_via_declared_synonym_group() -> None:
    """The drained13 optometry twins are one programme: declared variants
    fold to a single draft with the group recorded in the audit."""
    drafts, rejected = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc OPTOMETRY DEGREE COURSE"),
            claim(2, 7, "seats.programme_name", "BSc optometry degree course"),
            claim(3, 7, "seats.programme_name", "BSc OPTOMETRY"),
            claim(4, 7, "seats.intake", 40, unit="count"),
        ],
        mapping(),
    )
    assert len(drafts) == 1
    assert not any(
        "possible_duplicate_programme_name" in reason for reason in drafts[0].review_reasons
    )
    merges = [entry for entry in rejected if entry.get("reason") == DUPLICATE_PROGRAMME_MERGED]
    assert len(merges) == 2
    assert all(entry["synonym_group"] == "bachelor_optometry" for entry in merges)


def test_kuhs_siblings_clear_via_distinct_audit_not_fold() -> None:
    """KUHS-shaped distinct subjects (long prints that scored 0.5 on generic
    words) are adjudicated distinct: no flag, no fold, audit entry kept."""
    drafts, rejected = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "Bachelor of Science in Medical Biochemistry"),
            claim(2, 7, "curriculum.programme_name", "Bachelor of Science in Medical Microbiology"),
        ],
        mapping(),
    )
    assert len(drafts) == 2
    assert all(not draft.needs_review for draft in drafts)
    assert not any(entry.get("reason") == DUPLICATE_PROGRAMME_MERGED for entry in rejected)
    distinct = [entry for entry in rejected if entry.get("reason") == "distinct_programme_name"]
    assert len(distinct) == 1
    assert distinct[0]["distinctive_subject_jaccard"] == 0.0


def test_synonym_fold_keeps_a_members_attribute_and_its_claim() -> None:
    """The survivor never overwrites, but a folded member's gap-filling stays."""
    drafts, _ = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 7, "seats.programme_name", "BMLS"),
            claim(3, 7, "seats.intake", 40, unit="count", qualifier={"programme_name": "BMLS"}),
            claim(
                4,
                7,
                "curriculum.duration_months",
                48,
                unit="months",
                qualifier={"programme_name": "B.Sc. MLT"},
            ),
        ],
        mapping(),
    )
    [draft] = drafts
    assert draft.normalised_name == "bsc mlt"  # more backed fields
    assert draft.duration_months == 48
    assert draft.seats == 40
    assert draft.field_sources["seats.intake"] == "3"


def test_distinct_programmes_at_one_institution_are_not_merged() -> None:
    drafts, rejected = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 7, "seats.programme_name", "DMLT"),
        ],
        mapping(),
    )
    assert {draft.normalised_name for draft in drafts} == {"bsc mlt", "dmlt"}
    assert not any(entry.get("reason") == DUPLICATE_PROGRAMME_MERGED for entry in rejected)


def test_singular_plural_and_parenthetical_spellings_reach_the_synonym_group() -> None:
    """One declared programme, however the document spells it."""
    m = mapping()
    for spelling in (
        "Bachelor of Medical Laboratory Science",
        "Bachelor of Medical Laboratory Science (B.MLS)",
        "B.Sc. MLS",
        "BMLS",
    ):
        assert normalise_programme_name(spelling, m).key == "bsc mls", spelling

    drafts, rejected = programme_drafts(
        [
            claim(
                1,
                7,
                "curriculum.programme_name",
                "B.Sc. Medical Laboratory Technology (B.Sc. MLT)",
            ),
            claim(
                2,
                7,
                "seats.programme_name",
                "Bachelor of Medical Laboratory Science (B.MLS)",
            ),
        ],
        m,
    )
    assert len(drafts) == 1
    merges = [entry for entry in rejected if entry.get("reason") == DUPLICATE_PROGRAMME_MERGED]
    assert len(merges) == 1
    assert merges[0]["synonym_group"] == "bachelor_medical_laboratory"
    assert merges[0]["normalised_name"] == "bsc mls"
    assert merges[0]["merged_into_normalised_name"] == "bsc mlt"


def test_a_masters_degree_is_never_a_duplicate_of_a_bachelors() -> None:
    drafts, _ = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "BMLS"),
            claim(
                2,
                7,
                "curriculum.programme_name",
                "Master of Medical Laboratory Science - Medical Biochemistry",
            ),
        ],
        mapping(),
    )
    assert len(drafts) == 2
    assert not any(
        "possible_duplicate_programme_name" in reason
        for draft in drafts
        for reason in draft.review_reasons
    )


def test_bsc_and_msc_mlt_are_not_duplicates() -> None:
    drafts, _ = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. - Medical Lab Technology"),
            claim(2, 7, "curriculum.programme_name", "MSc- Medical Lab Technology"),
        ],
        mapping(),
    )
    assert len(drafts) == 2
    assert all(not draft.needs_review for draft in drafts)


def test_pg_diplomas_in_different_subjects_are_not_duplicates() -> None:
    drafts, _ = programme_drafts(
        [
            claim(
                1,
                7,
                "curriculum.programme_name",
                "Post Graduate Diploma in Analytical Chemistry (PGDAC)",
            ),
            claim(
                2,
                7,
                "curriculum.programme_name",
                "Post Graduate Diploma in Geriatric Medicine (PGDGM)",
            ),
        ],
        mapping(),
    )
    assert len(drafts) == 2
    assert all(not draft.needs_review for draft in drafts)


def test_unknown_credential_against_a_known_one_stays_ambiguous() -> None:
    """An unstated credential is UNKNOWN, not a licence to drop the pair.

    (The lab-abbreviated MLT spellings are now a declared synonym group and
    fold; this pair is undeclared, so the unknown credential stays flagged.)
    """
    drafts, _ = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "Laboratory Technology"),
            claim(2, 7, "curriculum.programme_name", "B.Sc. Laboratory Technology"),
        ],
        mapping(),
    )
    assert len(drafts) == 2
    assert all(draft.needs_review for draft in drafts)
    assert all(
        any("possible_duplicate_programme_name" in reason for reason in draft.review_reasons)
        for draft in drafts
    )


# ------------------------------------------------------- per-programme attribution


def test_qualified_claim_proves_only_its_own_programme() -> None:
    drafts, _ = programme_drafts(
        [
            claim(1, 9, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 9, "seats.programme_name", "DMLT"),
            claim(3, 9, "seats.intake", 30, unit="count", qualifier={"programme_name": "DMLT"}),
        ],
        mapping(),
    )
    by_name = {draft.normalised_name: draft for draft in drafts}
    assert by_name["dmlt"].seats == 30
    assert by_name["bsc mlt"].seats is None
    assert "seats.intake" not in by_name["bsc mlt"].field_sources


def test_qualified_claim_outranks_entity_level_claim_for_the_same_field() -> None:
    drafts, _ = programme_drafts(
        [
            claim(1, 9, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 9, "seats.programme_name", "DMLT"),
            claim(3, 9, "seats.intake", 30, unit="count", confidence=0.5),
            claim(
                4,
                9,
                "seats.intake",
                60,
                unit="count",
                confidence=0.9,
                qualifier={"programme_name": "DMLT"},
            ),
        ],
        mapping(),
    )
    by_name = {draft.normalised_name: draft for draft in drafts}
    assert by_name["dmlt"].seats == 60
    assert by_name["dmlt"].field_sources["seats.intake"] == "4"
    assert by_name["bsc mlt"].seats == 30
    assert by_name["bsc mlt"].field_sources["seats.intake"] == "3"


def test_entity_level_claim_resolves_from_the_best_claim_per_field() -> None:
    """No qualifier: the best claim proves the field, and its id is recorded."""
    drafts, _ = programme_drafts(
        [
            claim(1, 9, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 9, "seats.programme_name", "DMLT"),
            claim(3, 9, "seats.intake", 30, unit="count", confidence=0.5),
            claim(4, 9, "seats.intake", 50, unit="count", confidence=0.9),
        ],
        mapping(),
    )
    assert len(drafts) == 2
    for draft in drafts:
        assert draft.seats == 50
        assert draft.field_sources["seats.intake"] == "4"
        assert "attribute_programme_ambiguous" not in draft.review_reasons


def test_attribute_from_an_extraction_naming_another_programme_does_not_bleed() -> None:
    """Unqualified duration from a fellowship syllabus extraction (ext 99)
    must not land on the sibling B.Sc. MLT draft; the draft is flagged."""
    drafts, _ = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. MLT", extraction_id=1),
            claim(
                2,
                7,
                "curriculum.programme_name",
                "Post Doctoral Fellowship in Laboratory Medicine",
                extraction_id=99,
            ),
            claim(3, 7, "curriculum.duration_months", 12, unit="months", extraction_id=99),
        ],
        mapping(),
    )
    by_name = {draft.normalised_name: draft for draft in drafts}
    mlt = by_name["bsc mlt"]
    assert mlt.duration_months is None
    assert "curriculum.duration_months" not in mlt.field_sources
    assert "attribute_programme_mismatch" in mlt.review_reasons
    assert mlt.needs_review is True
    fellowship = by_name["post doctoral fellowship laboratory medicine"]
    assert fellowship.duration_months == 12
    assert fellowship.field_sources["curriculum.duration_months"] == "3"
    assert "attribute_programme_mismatch" not in fellowship.review_reasons


def test_attribute_from_an_extraction_naming_the_same_programme_still_applies() -> None:
    drafts, _ = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. MLT", extraction_id=1),
            claim(2, 7, "curriculum.duration_months", 48, unit="months", extraction_id=1),
        ],
        mapping(),
    )
    [draft] = drafts
    assert draft.duration_months == 48
    assert "attribute_programme_mismatch" not in draft.review_reasons
    assert draft.needs_review is False


def test_attribute_from_an_extraction_naming_no_programme_still_applies() -> None:
    """No programme named in the claim's extraction: today's entity-level rule."""
    drafts, _ = programme_drafts(
        [
            claim(1, 7, "curriculum.programme_name", "B.Sc. MLT", extraction_id=1),
            claim(2, 7, "curriculum.duration_months", 48, unit="months", extraction_id=77),
        ],
        mapping(),
    )
    [draft] = drafts
    assert draft.duration_months == 48
    assert "attribute_programme_mismatch" not in draft.review_reasons


def test_ambiguous_recognition_is_unknown_and_reviewed() -> None:
    drafts, _ = programme_drafts(
        [
            claim(1, 8, "curriculum.programme_name", "B.Sc. MLT"),
            claim(2, 8, "accreditation.recognition_status", "Accredited"),
        ],
        mapping(),
    )
    draft = drafts[0]
    assert draft.recognition_status == "unknown"
    assert "recognition_value_ambiguous" in draft.review_reasons


def test_dedupe_audit_calls_distinct_pdfs_false_positives() -> None:
    entries = [
        {
            "url": "https://a.ac.in/Annual-Report-2021-22.pdf",
            "compared_url": "https://a.ac.in/Annual-Report-2022-23.pdf",
            "similarity": 1.0,
            "hamming_distance": 0,
            "mode": "simhash",
            "source_id": "institution_sites",
        },
        {
            "url": "https://b.ac.in/prospectus.pdf",
            "compared_url": "https://mirror.example/prospectus.pdf",
            "similarity": 1.0,
            "hamming_distance": 0,
            "mode": "simhash",
            "source_id": "institution_sites",
        },
    ]
    report = audit(entries)
    assert report.total == 2
    assert report.false_positives == 1
    assert report.boilerplate == 1
    assert report.false_positive_ratio == 0.5
    assert report.by_source["institution_sites"]["false_positive"] == 1


def test_dedupe_audit_reads_run_metadata_and_never_invents_urls() -> None:
    summary = {
        "metadata": {
            "dedupe": [
                {
                    "url": "https://x.ac.in/a.pdf",
                    "compared_url": "https://x.ac.in/b.pdf",
                    "similarity": 0.98,
                    "mode": "simhash",
                }
            ]
        }
    }
    report = audit_from_run(summary)
    assert report.total == 1
    assert report.false_positives == 1
    assert report.examples[0].url == "https://x.ac.in/a.pdf"


def test_dedupe_url_identity_helpers() -> None:
    assert document_stem("https://a.ac.in/x/Annual-Report-2021-22.pdf") == "annual report 2021 22"
    assert is_same_document("https://a.ac.in/a.pdf", "https://b.ac.in/a.pdf") is True
    assert is_same_document("https://a.ac.in/list?page=1", "https://a.ac.in/list?page=2") is True
    assert is_same_document("https://a.ac.in/a.pdf", "https://a.ac.in/b.pdf") is False
    assert classify({"url": "https://a.ac.in/a.pdf", "mode": "simhash"}).verdict == "unknown"


# ------------------------------------------------------------------ wave-2 seat predicates


def test_wave2_seat_predicates_materialise_with_field_sources() -> None:
    """``seats.sanctioned`` / ``seats.duration_months`` are consumed when present."""
    claims = [
        claim(1, 9, "seats.programme_name", "B.Sc. MLT"),
        claim(2, 9, "seats.sanctioned", 50, unit="count"),
        claim(3, 9, "seats.duration_months", 24, unit="months"),
    ]
    drafts, rejected = programme_drafts(claims, mapping())

    assert rejected == []
    draft = drafts[0]
    assert (draft.seats, draft.duration_months) == (50, 24)
    assert draft.field_sources["seats.sanctioned"] == "2"
    assert draft.field_sources["seats.duration_months"] == "3"
    assert draft.needs_review is False


def test_seats_intake_takes_precedence_over_the_sanctioned_spelling() -> None:
    """One number, two spellings: the canonical predicate wins when both exist."""
    claims = [
        claim(1, 3, "seats.programme_name", "B.Sc. MLT"),
        claim(2, 3, "seats.intake", 60, unit="count"),
        claim(3, 3, "seats.sanctioned", 45, unit="count"),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].seats == 60
    assert drafts[0].field_sources["seats.intake"] == "2"
    assert "seats.sanctioned" not in drafts[0].field_sources


def test_seats_total_aggregate_never_materialises_into_a_programme_row() -> None:
    """The aggregate vocabulary is not a per-programme intake.

    `seats.total` is an aggregate across programmes/institutions (a printed
    Total row); writing it into one programme's seats column is the Stanley
    mismatch. A document that states only an aggregate leaves seats NULL —
    UNKNOWN is a value, and a wrong attribution is worse than none.
    """
    claims = [
        claim(1, 3, "seats.programme_name", "B.Sc. MLT"),
        claim(2, 3, "seats.total", 136, unit="count"),
        claim(3, 3, "seats.admitted", 18, unit="count"),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].seats is None
    assert "seats.total" not in drafts[0].field_sources
    assert "seats.admitted" not in drafts[0].field_sources


def test_curriculum_duration_takes_precedence_over_the_seat_matrix_duration() -> None:
    claims = [
        claim(1, 4, "seats.programme_name", "B.Sc. MLT"),
        claim(2, 4, "curriculum.duration_months", 48, unit="months"),
        claim(3, 4, "seats.duration_months", 24, unit="months"),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].duration_months == 48
    assert drafts[0].field_sources["curriculum.duration_months"] == "2"


def test_seat_duration_with_a_non_month_unit_is_never_consumed() -> None:
    claims = [
        claim(1, 6, "seats.programme_name", "B.Sc. MLT"),
        claim(2, 6, "seats.duration_months", 4, unit="count"),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].duration_months is None
    assert "seats.duration_months" not in drafts[0].field_sources


def test_semesters_are_still_never_converted_to_months() -> None:
    """No derivation: 8 semesters does not become 48 months at this stage."""
    claims = [
        claim(1, 5, "seats.programme_name", "B.Sc. MLT"),
        claim(2, 5, "curriculum.semesters", 8, unit="count"),
    ]
    drafts, _ = programme_drafts(claims, mapping())

    assert drafts[0].duration_months is None
    assert "curriculum.semesters" not in drafts[0].field_sources


# ------------------------------------------------------------------ wave-8 aggregate guard


def _fixture_claims() -> list[dict]:
    """The committed W8 fixture: seats.intake=20 (row) + seats.total=195 (Total)."""
    import json
    from pathlib import Path

    path = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "programmes"
        / "seat_matrix_row_plus_total.json"
    )
    return json.loads(path.read_text())["claims"]


def test_row_intake_lands_and_printed_aggregate_is_refused() -> None:
    """One document, two seat numbers: only the row value is a per-programme intake.

    ``seats.total`` is an institution/document-level aggregate (the printed
    Total row). It is discarded with an explicit reason so an auditor can see
    the value was read and deliberately not used; the claim itself stays in
    ``claims`` — append-only evidence is never lost.
    """
    drafts, rejected = programme_drafts(_fixture_claims(), mapping())

    assert len(drafts) == 1
    draft = drafts[0]
    assert draft.normalised_name == "bsc mlt"
    assert draft.seats == 20
    assert draft.field_sources == {"seats.programme_name": "1", "seats.intake": "2"}
    assert "seats.total" not in draft.field_sources
    refusals = [item for item in rejected if item.get("reason") == AGGREGATE_SEATS_REFUSED]
    assert refusals == [
        {
            "claim_id": 3,
            "institution_id": 1,
            "value": 195,
            "reason": AGGREGATE_SEATS_REFUSED,
        }
    ]


def test_aggregate_only_document_still_materialises_with_null_seats() -> None:
    """UNKNOWN is a value: no aggregate ⇒ NULL seats, never a guessed number."""
    claims = [
        claim(1, 3, "seats.programme_name", "B.Sc. MLT"),
        claim(2, 3, "seats.total", 195, unit="count"),
    ]
    drafts, rejected = programme_drafts(claims, mapping())

    assert drafts[0].seats is None
    assert rejected[0]["reason"] == AGGREGATE_SEATS_REFUSED
    assert rejected[0]["value"] == 195
