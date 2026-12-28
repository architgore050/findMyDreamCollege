"""Accreditation / recognition family (hard-filter input, brief §12)."""

from __future__ import annotations

from fmd.extract.schemas.base import ExtractedField, FamilyDocument, FieldSpec

#: A Bill being passed is a legislative event, never an accreditation record.
#: Both lookaheads must hit, so a recognition clause that merely cites an Act
#: ("recognised under Section 2(f) of the UGC Act") is untouched.
_BILL_PASSED = (
    r"(?is)(?=.*\bbill\b)(?=.*\b(?:passed|enacted)\b)",
    r"(?s)(?=.*विधेयक)(?=.*(?:पारित|प्रस्तुत))",
)

#: `body` must name an issuer, not the law that established the institution.
#: An Act/Ordinance quote is rejected only when nothing in it marks a
#: recognition record (a regulator, a grade/status word, a notification or a
#: UGC/NAAC/PCI reference): "UNIVERSITY LISTED IN UGC AS PER SECTION 2(F) OF
#: THE UGC ACT" and "notified ... as a State Private University under the ...
#: Act" are recognition, while "established under the Azim Premji University
#: Act" names no issuer.
_BODY_ESTABLISHMENT_ONLY = (
    r"(?is)^(?!.*(?:recogni[sz]|approv|accredit|affiliat|notif|grade|status|valid|"
    r"2\s*\(\s*f\s*\)|12\s*\(\s*b\s*\)|NAAC|UGC|PCI|AICTE|NMC|MCI|NCISM|NCTE|"
    r"medical council|state council))"
    r"(?=.*\b(?:act|ordinance)\b)"
    r"(?=.*\b(?:establish\w*|constitut\w*|incorporat\w*|passed|enacted|"
    r"parliament|legislature)\b)",
    r"(?s)^(?!.*(?:मान्यता|मान्य|स्वीकृति))"
    r"(?=.*(?:अधिनियम|विधेयक))(?=.*(?:स्थापित|स्थापना|संसद|पारित))",
)

#: The AISHE code is the exact join key to ``entities.aishe_code`` (migration
#: 0016). A quote may carry its printed label ("AISHE Code: U-0523"); the claim
#: value is the code alone. The pattern is a narrowing of the resolved span,
#: never a search of the rest of the document: when the quote holds no code the
#: field is unparseable and abstains.
_AISHE_CODE = r"(?i)\b([A-Z][\s.\-_/–—−]*\d{1,6})\b"

#: A recognition *status* quote must state recognition wording, not merely name
#: a body or describe what it prescribes. "The Course of Study ... prescribed
#: by the Indian Council of Agricultural Research" is a curriculum statement,
#: not a recognition status.
_RECOGNITION_WORDING = (
    r"(?is)\b(?:recogni[sz]\w*|approv\w*|accredit\w*|affiliat\w*|provisional|"
    r"withdrawn|valid\w*|grade|status)\b"
    r"|मान्यता|मान्य|स्वीकृत|स्वीकृति|प्रत्यायन|श्रेणी"
)


class Accreditation(FamilyDocument):
    FAMILY = "accreditation"
    SPECS = {
        "institution_name": FieldSpec("accreditation.institution_name", unit_kind="text"),
        "aishe_code": FieldSpec(
            "accreditation.aishe_code", unit_kind="text", value_pattern=_AISHE_CODE
        ),
        "programme_name": FieldSpec("accreditation.programme_name", unit_kind="text"),
        "naac_grade": FieldSpec("accreditation.naac_grade", unit_kind="grade"),
        "recognition_status": FieldSpec(
            "accreditation.recognition_status",
            unit_kind="text",
            quote_requires=_RECOGNITION_WORDING,
            quote_rejects=_BILL_PASSED,
            # A NAAC/UGC statement is the institution's recognition, not one
            # programme's: re-attribute it to the predicate that owns it
            # (recorded as rerouted_from) instead of losing the fact to the
            # verifier's scope backstop. The registry keeps the same patterns
            # as the backstop for a duplicate when the institution field
            # already resolved.
            reroute_to="accreditation.institution_recognition_status",
        ),
        "institution_recognition_status": FieldSpec(
            "accreditation.institution_recognition_status",
            unit_kind="text",
            quote_rejects=_BILL_PASSED,
            # A bare grade ("A+", "B") in this slot is the NAAC grade fact, not
            # a recognition status: re-attribute it to the grade predicate
            # (recorded as rerouted_from) so it stays scoreable and never
            # competes with UGC 2(f)/12B/Section-III wording.
            grade_reroute_to="accreditation.naac_grade",
            records_polarity=True,
        ),
        "recognition_body": FieldSpec(
            "accreditation.body",
            unit_kind="text",
            quote_rejects=_BILL_PASSED + _BODY_ESTABLISHMENT_ONLY,
        ),
        "valid_until": FieldSpec("accreditation.valid_until", unit_kind="date"),
        "affiliated_university": FieldSpec("accreditation.affiliated_university", unit_kind="text"),
    }

    institution_name: ExtractedField | None = None
    aishe_code: ExtractedField | None = None
    programme_name: ExtractedField | None = None
    naac_grade: ExtractedField | None = None
    recognition_status: ExtractedField | None = None
    institution_recognition_status: ExtractedField | None = None
    recognition_body: ExtractedField | None = None
    valid_until: ExtractedField | None = None
    affiliated_university: ExtractedField | None = None
