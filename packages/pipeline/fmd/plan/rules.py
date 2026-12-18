"""Family-detection rules as data (planner invariant 7).

Every signal is a lowercase token matched against a normalised view of one
document attribute. There are no source ids and no institution names here: the
vocabulary describes *document shapes* that the extraction schemas already
model, and a deployment can replace :data:`DEFAULT_RULES` wholesale.

Signal channels (one score contribution each, weights in :class:`SignalWeights`):

* ``url`` tokens match the URL path and query.
* ``anchor`` tokens match the text of the link that produced the URL.
* ``extension`` matches the URL's file extension.
* ``text`` tokens match the first page(s) of extracted text (T0 sample).
* ``heading`` tokens match *heading-shaped* lines of the sample (short,
  non-sentence lines such as ``Annual Report 2023-24`` or ``5. PLACEMENTS``).
* ``title`` tokens match the document's title line — the first heading-shaped
  line. A document that names itself on its cover is decided by its cover: when
  exactly one family's title tokens fire, that family wins outright
  (``title_decisive``) and no body-table noise can tie it.
* ``recurring`` tokens count occurrences; a token that recurs at least
  ``recurring_min`` times contributes once. A fee structure repeats the word
  ``fee`` dozens of times; an office order that mentions a fee once does not.
* ``structure`` is the confidence weight the planner assigns to a filename-shape
  family hint (:func:`fmd.plan.roles.family_hints_from_structure`); it is the
  weakest tier and only fires when registry, text and URL token evidence are
  all silent.

``negative_*`` tokens are the veto channel. A URL like
``Guidelines-…-Fee-for-recognition-of-Institution-as-Research-Centre-for-Ph.D-Course``
contains the token ``fee`` but the fee is an administrative charge paid by the
institution, not a student fee structure. When a negative token matches a
channel, that channel's positive vote is cancelled (and the veto is recorded in
the returned signals), so the family cannot be declared from it alone. A
negative match in the text sample cancels every text-derived channel of that
family (``text``, ``heading``, ``recurring`` and ``title``) — the cover text of
the observed administrative order names ``Fee Details`` and ``Annual fee`` while
never being a student fee structure.

**Prospectus shape chain.** A prospectus / admission brochure is a bundle of
several families (fees, intake, curriculum), so a bare ``prospectus`` vote
cannot pick one. When the prospectus identity appears in the title or heading
lines of the acquired text, the chain resolves the document by its own tables:
fee table rows → ``fee_structure``, else intake table rows → ``seat_matrix``.
A prospectus whose tables say neither gets no family from the chain: identity
is not a default. The resolution and the row counts are recorded in the
signals; the pseudo-family ``prospectus`` never escapes :func:`detect_family`.

Weights and the accept floor are separate from the rules so a stricter run does
not need a code fork. A rule that scores on three independent tokens is stronger
than one that repeats a single token, because each token contributes once.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from fmd.plan.vocabulary import normalise, token_pattern


@dataclass(frozen=True)
class SignalWeights:
    """Contribution of one independent token match, per signal (0..1 each)."""

    url: float = 0.35
    anchor: float = 0.45
    extension: float = 0.20
    text: float = 0.30
    #: One heading-shaped line naming the family ("Annual Report 2023-24").
    text_heading: float = 0.35
    #: One recurring token (occurs >= recurring_min times in the sample).
    text_recurring: float = 0.20
    #: The document's title line naming the family — cover-page identity.
    title: float = 0.35
    #: Confidence the planner assigns to a filename-shape family hint
    #: (:mod:`fmd.plan.roles`); the weakest acceptance tier.
    structure: float = 0.30
    #: A prospectus resolved by its own fee/intake table rows.
    shape_table: float = 0.35
    #: Prospectus-shape identity itself (cover announces a prospectus).
    shape_identity: float = 0.30
    #: Minimum winning score for a family to be declared.
    min_score: float = 0.45
    #: Minimum distance from the runner-up; below this the document is ambiguous.
    margin: float = 0.10
    #: Distinct matched tokens a winner needs before it can be declared. One
    #: keyword can be a coincidence ("placement" inside "replacement", "fee" in
    #: an administrative order); the same token seen through two channels is
    #: still one signal. Below this the document is ``ambiguous_family``.
    min_independent_signals: int = 2
    #: Occurrences needed before a recurring token counts.
    recurring_min: int = 3
    #: Table rows needed before a prospectus resolves to fee/seat.
    table_min_rows: int = 3


@dataclass(frozen=True)
class FamilyRule:
    family: str
    url_tokens: tuple[str, ...] = ()
    anchor_tokens: tuple[str, ...] = ()
    text_tokens: tuple[str, ...] = ()
    #: Tokens matched against heading-shaped lines ("Annual Report 2023-24").
    heading_tokens: tuple[str, ...] = ()
    #: Tokens counted across the sample; each token with >= ``recurring_min``
    #: occurrences contributes once (independent of the other channels).
    recurring_tokens: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()
    #: Phrases that mark an administrative sense of an otherwise evidential
    #: word ("fee" in *Fee for recognition of Institution as Research Centre*).
    #: A match cancels the vote of the channel it appears in.
    negative_url_tokens: tuple[str, ...] = ()
    negative_anchor_tokens: tuple[str, ...] = ()
    negative_text_tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScopeRules:
    """Document-kind scope gate: what a document *is*, not where it came from.

    A one-family-per-document plan is only honest when the document can satisfy
    that family's scope. An institution-level report (NIRF, IQAC, annual
    report, AQAR, SSR) cannot satisfy a programme-scoped family, and a
    multi-programme prospectus cannot attribute a per-programme number to one
    programme when the family has no programme-identifying field. Both are
    decided from cover identity + table shape (content), never from a URL token
    or a source declaration; a registry-declared family is never reconsidered.

    ``institution_families`` names the families that are institution-scoped
    (their predicates describe the institution as a whole).
    ``programme_attributable`` names the families whose schema can tie a value
    to one programme row (a programme-name or programme-row context field).
    ``multi_programme_min_rows`` is how many programme-labelled numeric rows a
    document must print before it counts as a multi-programme table.
    """

    institution_identity: tuple[str, ...] = (
        "annual report",
        "annual quality assurance",
        "aqar",
        "ssr",
        "self study report",
        "self study",
        "self appraisal",
        "iqac",
        "nirf",
        "national institutional ranking framework",
        "peer team",
        "वार्षिक रिपोर्ट",
    )
    multi_programme_identity: tuple[str, ...] = (
        "prospectus",
        "admission brochure",
        "admissions brochure",
    )
    #: Placement claims are entity-scoped too: a NIRF/annual-report placement
    #: table reports the institution's placed count and median salary, and the
    #: placement schema has no programme row to attribute them to. Rerouting it
    #: to accreditation discarded the placement evidence.
    institution_families: tuple[str, ...] = ("accreditation", "placement_report")
    programme_attributable: tuple[str, ...] = (
        "accreditation",
        "curriculum",
        "seat_matrix",
    )
    multi_programme_min_rows: int = 2


@dataclass(frozen=True)
class NonProgrammeRule:
    """A document shape that is genuinely not programme evidence.

    ``kind`` is the stable shape code recorded in the plan signals;
    ``tokens`` are lowercase identity phrases matched against the cover area of
    the text sample (a body section does not make the document that shape: a
    brochure's hostel-facilities page is not a hostel-rules document).
    """

    kind: str
    tokens: tuple[str, ...]


#: Shapes measured as non-programme documents (drained13i, 2026-12-17): of 55
#: documents read and abstained as ``family_undetected_text``, many were
#: administrative material (codes of conduct, hostel rules, financial
#: statements, telephone directories, council minutes) that a family rule can
#: never classify. Recording the shape is an answer about the document, not a
#: detection failure; a document matching no shape keeps the honest
#: ``family_undetected_text`` reason. Ordered: the first matching shape wins
#: when a cover carries more than one identity phrase.
DEFAULT_NON_PROGRAMME_SHAPES: tuple[NonProgrammeRule, ...] = (
    NonProgrammeRule(
        "hostel_rules", ("hostel rules", "hostel and mess", "mess charges", "hostel charges")
    ),
    NonProgrammeRule(
        "code_of_conduct",
        ("code of conduct", "disciplinary code", "conduct and academic integrity"),
    ),
    NonProgrammeRule("anti_ragging", ("anti ragging", "ragging prevention")),
    NonProgrammeRule("grievance_redressal", ("grievance redressal", "grievance cell")),
    NonProgrammeRule(
        "it_policy",
        (
            "it and network policies",
            "e governance policy",
            "information technology policy",
            "acceptable use",
        ),
    ),
    NonProgrammeRule("mandatory_disclosure", ("mandatory disclosure",)),
    NonProgrammeRule(
        "institutional_information",
        (
            "information to be submitted to university grants commission",
            "aicte file no",
        ),
    ),
    NonProgrammeRule(
        "gazette_notification",
        (
            "gazette of india",
            "extraordinary gazette",
            "gazette extraordinary",
            "government gazette",
            # Every gazette prints this line under its masthead; a document
            # that carries it is an official publication, not programme text.
            "published by authority",
        ),
    ),
    NonProgrammeRule("pay_matrix", ("pay matrix", "pay level", "pay commission", "pay scale")),
    NonProgrammeRule(
        "financial_statement",
        (
            "statement of income",
            "balance sheet",
            "statement of financial position",
            "income and expenditure",
            "audited financial",
        ),
    ),
    NonProgrammeRule("telephone_directory", ("telephone directory", "contact directory")),
    NonProgrammeRule(
        "academic_council_minutes",
        ("academic council meeting", "meeting of the academic council", "board of studies meeting"),
    ),
    NonProgrammeRule(
        "admission_policy",
        (
            "admission cancellation",
            "fee refund policy",
            "refund of fees",
            "refund of fee",
            "refund policy",
        ),
    ),
    NonProgrammeRule(
        "student_notice",
        ("provisionally selected", "called for interview", "admit card", "waiting list"),
    ),
    NonProgrammeRule("faculty_details", ("teaching staff of", "faculty details")),
    # The administrative classes measured in the drained13aa corpus
    # (2026-12-18): of 196 documents read and abstained as
    # ``family_undetected_text``, the covers were overwhelmingly statutes,
    # rules, notifications, forms and allotment lists that no family rule can
    # ever classify. The tokens are cover-identity phrases taken from the
    # documents' own titles ("THE ASSAM GAZETTE", "In exercise of the powers
    # conferred", "PROVISIONAL ALLOTMENT LIST", "ADMISSION CANCELLATION AND FEE
    # REFUND POLICY"), never institution names. Appended after the existing
    # shapes so a document already named by a narrower shape keeps that kind.
    NonProgrammeRule(
        "application_form",
        (
            # Identity of a form, not a document that merely lists one section
            # ("Guidelines, Application Form, Fee & Other details" is an
            # administrative guidelines document, decided by its fee veto).
            "application form for",
            "application for the post",
            "admission form",
            "declaration form",
            "hostel application form",
            "application online",
            "booking form",
        ),
    ),
    NonProgrammeRule(
        "statutory_act",
        (
            "an act to",
            "be it enacted by parliament",
            "arrangement of sections",
            "the right to information act",
        ),
    ),
    NonProgrammeRule(
        "statutory_rules",
        (
            # "hereby makes the following rules" / "... regulations"
            "the following rules",
            "the following regulations",
            "rules and regulations",
            "academic rules",
            "academic regulations",
            "ph.d. regulations",
            "bye laws",
            "byelaws",
        ),
    ),
    NonProgrammeRule(
        "government_notification",
        (
            # The boilerplate every statutory notification opens with.
            "in exercise of the powers conferred",
            # Government eOffice documents carry this footer in their header.
            "generated from eoffice",
            "national commission for allied and healthcare professions",
            "national commission for allied and health care professions",
            "state allied and healthcare council",
            "is pleased to",
            "office memorandum",
            "government order",
            "proceedings of the",
        ),
    ),
    NonProgrammeRule(
        "seat_allocation",
        (
            "seat allocation",
            "seat allotment",
            "allotment list",
            "provisional allotment",
            "merit list",
            "vacancy seat",
            "vacant seat",
        ),
    ),
    NonProgrammeRule(
        "handbook",
        ("handbook", "user guide", "userguide", "guidebook", "guidelines for students"),
    ),
    NonProgrammeRule(
        "contact_page",
        ("contact us", "contact details", "reach us", "address for correspondence"),
    ),
)

#: Cover area (characters) a non-programme identity is read from.
NON_PROGRAMME_COVER_CHARS = 1200


@dataclass(frozen=True)
class PlanRules:
    """A complete rule set; ``min_mentions`` keeps entity mining bounded."""

    families: tuple[FamilyRule, ...] = ()
    weights: SignalWeights = field(default_factory=SignalWeights)
    scope: ScopeRules = field(default_factory=ScopeRules)
    #: Shapes that are not programme evidence, recorded with their kind.
    non_programme: tuple[NonProgrammeRule, ...] = ()


DEFAULT_RULES = PlanRules(
    non_programme=DEFAULT_NON_PROGRAMME_SHAPES,
    families=(
        FamilyRule(
            family="placement_report",
            url_tokens=("placement", "placements", "career", "recruit"),
            anchor_tokens=("placement report", "placement", "career", "recruit", "प्लेसमेंट"),
            text_tokens=(
                "placement rate",
                "students placed",
                "median salary",
                "recruiters",
                "placement report",
                "campus placement",
                "placement cell",
                "placement statistics",
                "number of students placed",
                "highest salary",
                "average salary",
                "प्लेसमेंट",
                "नियुक्त छात्र",
            ),
            heading_tokens=(
                "placement report",
                "placement",
                "placements",
                "campus placement",
                "प्लेसमेंट",
            ),
            recurring_tokens=("placement", "placements", "प्लेसमेंट"),
            extensions=(),
        ),
        FamilyRule(
            family="fee_structure",
            url_tokens=("fee", "fees", "tuition", "fee-order"),
            anchor_tokens=("fee structure", "tuition fee", "fee order", "fee notification", "शुल्क"),
            text_tokens=(
                "tuition fee",
                "fee structure",
                "hostel fee",
                "per annum",
                "fee details",
                "annual fee",
                "fee & other details",
                "fee and other details",
                "fee schedule",
                "fee circular",
                "fee notification",
                "fee payable",
                "prescribed fee",
                "course fee",
                "programme fee",
                "admission fee",
                "mess fee",
                "library fee",
                "examination fee",
                "caution deposit",
                "fee shall be",
                # Devanagari fee vocabulary. Bare "फीस" is deliberately absent:
                # it would fire inside "फीसदी" (percent) in any Hindi table.
                "शुल्क विवरण",
                "वार्षिक शुल्क",
                "ट्यूशन फीस",
                "परीक्षा शुल्क",
                "शुल्क संरचना",
                "शुल्क",
            ),
            heading_tokens=(
                "fee structure",
                "fee schedule",
                "fee circular",
                "fee notification",
                "fee details",
                "fees payable",
                "fee & other details",
                "fee and other details",
                "शुल्क विवरण",
                "शुल्क संरचना",
                "शुल्क",
            ),
            recurring_tokens=("fee", "fees", "tuition fee", "hostel fee", "mess fee", "शुल्क"),
            extensions=(),
            # Observed 2026-11-17 (RUHS): "Guidelines … Fee for recognition of
            # Institution as Research Centre for Ph.D. Course" — an
            # administrative order whose URL token "fee" is an institution-paid
            # charge, never a student fee structure. Any of these phrases
            # cancels the fee vote of the channel it appears in.
            # A refund policy is about returning fees, not about charging
            # them: it prints no fee table and must never inherit the fee
            # family from the word "fee" in its title. Measured 2026-12-18 in
            # the drained13aa corpus (Fee Refund Policy, Refund of Fees).
            negative_url_tokens=(
                "fee for recognition",
                "recognition of institution",
                "research centre",
                "research center",
                "affiliation fee",
                "inspection fee",
                "revaluation fee",
                "re-evaluation fee",
                "refund",
            ),
            negative_anchor_tokens=(
                "fee for recognition",
                "recognition of institution",
                "research centre",
                "research center",
                "affiliation fee",
                "inspection fee",
                "refund",
            ),
            negative_text_tokens=(
                "fee for recognition",
                "recognition of institution",
                "research centre",
                "research center",
                "affiliation fee",
                "inspection fee",
                "revaluation fee",
                "re-evaluation fee",
                # Full phrases, not the bare word: a fee structure may state
                # that a deposit is refundable without being a refund policy.
                "fee refund",
                "refund of fee",
                "refund of fees",
                "refund policy",
            ),
        ),
        FamilyRule(
            family="seat_matrix",
            url_tokens=("seat", "seats", "matrix", "intake", "cutoff", "cut-off"),
            anchor_tokens=(
                "seat matrix",
                "sanctioned intake",
                "intake",
                "cutoff",
                "सीट मैट्रिक्स",
                "प्रवेश क्षमता",
            ),
            text_tokens=(
                "seat matrix",
                "sanctioned intake",
                "number of seats",
                "intake capacity",
                "seats available",
                "sanctioned strength",
                "seat distribution",
                "distribution of seats",
                "intake statement",
                "intake position",
                "सीट मैट्रिक्स",
                "प्रवेश क्षमता",
                "सीट संख्या",
                "सीटें",
                "स्वीकृत क्षमता",
            ),
            heading_tokens=(
                "seat matrix",
                "sanctioned intake",
                "intake capacity",
                "number of seats",
                "seat distribution",
                "सीट मैट्रिक्स",
                "प्रवेश क्षमता",
                "सीट संख्या",
            ),
            recurring_tokens=("seat", "seats", "intake", "सीट", "सीटें"),
            extensions=(),
        ),
        FamilyRule(
            family="accreditation",
            url_tokens=(
                "naac",
                "accredit",
                "aqar",
                "ssr",
                "nirf",
                "iqac",
                "annual report",
                "annualreport",
                "self study",
                "selfstudy",
            ),
            anchor_tokens=(
                "naac",
                "accreditation",
                "grade",
                "cgpa",
                "aqar",
                "ssr",
                "nirf",
                "iqac",
                "annual report",
                "self study",
                "self appraisal",
                "annual quality assurance",
                "वार्षिक रिपोर्ट",
                "मान्यता प्राप्त",
            ),
            text_tokens=(
                "naac",
                "accredited",
                "cgpa",
                "grade",
                "aqar",
                "ssr",
                "annual report",
                "national assessment and accreditation council",
                "national institutional ranking framework",
                "self study report",
                "self appraisal",
                "annual quality assurance report",
                "iqac",
                "internal quality assurance",
                "peer team",
                "वार्षिक रिपोर्ट",
                "मान्यता प्राप्त",
                "एनएएसी",
                "राष्ट्रीय मूल्यांकन एवं प्रत्यायन परिषद",
            ),
            heading_tokens=(
                "annual report",
                "naac",
                "accreditation",
                "aqar",
                "ssr",
                "nirf",
                "iqac",
                "self study report",
                "annual quality assurance report",
                "national institutional ranking framework",
                "वार्षिक रिपोर्ट",
                "एनएएसी",
            ),
            recurring_tokens=(
                "naac",
                "accreditation",
                "accredited",
                "aqar",
                "ssr",
                "nirf",
                "iqac",
                "एनएएसी",
            ),
            extensions=(),
        ),
        FamilyRule(
            family="curriculum",
            url_tokens=("syllabus", "curriculum", "syllabi", "prospectus"),
            anchor_tokens=(
                "syllabus",
                "curriculum",
                "prospectus",
                "course structure",
                "पाठ्यक्रम",
                "सिलेबस",
            ),
            text_tokens=(
                "semester",
                "course code",
                "curriculum",
                "credit",
                "eligibility criteria",
                "duration of the course",
                "medium of instruction",
                "course content",
                "scheme of examination",
                "programme outcomes",
                "course objectives",
                # A programme catalogue / syllabus table names its own shape.
                # Observed 2026-12-17 (drained13i): academic information
                # booklets and B.Sc. allied-health syllabus tables were read and
                # discarded; the cover says "ACADEMIC INFORMATION BOOKLET" and
                # the tables print "Clinical Hours"/"Total Hours" per semester.
                "academic information booklet",
                "degrees and programs",
                "programme structure",
                "course structure",
                "clinical hours",
                "total hours",
                "पाठ्यक्रम",
                "सिलेबस",
                "पाठ्यचर्या",
                "विषय सूची",
            ),
            heading_tokens=(
                "curriculum",
                "syllabus",
                "course structure",
                "scheme of examination",
                "academic information booklet",
                "programme structure",
                "पाठ्यक्रम",
                "सिलेबस",
            ),
            recurring_tokens=("semester", "curriculum", "syllabus", "पाठ्यक्रम"),
            extensions=(),
        ),
        FamilyRule(
            family="exam_notification",
            # A bare "notification" is a generic administrative heading (a fee
            # circular and a Ph.D. affiliation notice both carry it). Only an
            # exam-shaped URL defers/accepted on URL evidence. Schedule-shaped
            # headings ("Examination Schedule", "Date Sheet") are deliberately
            # absent: a date sheet is not a registration notification (W5
            # negative guard).
            url_tokens=(
                "examination",
                "entrance",
                "exam-notification",
                "admission-notification",
                "exam-schedule",
            ),
            anchor_tokens=("notification", "entrance", "exam", "schedule", "परीक्षा"),
            text_tokens=(
                "entrance test",
                "last date",
                "application form",
                "examination",
                "परीक्षा",
                "प्रवेश परीक्षा",
                "परीक्षा अधिसूचना",
                "आवेदन पत्र",
            ),
            heading_tokens=(
                "examination notification",
                "admission notification",
                "entrance examination",
                "registration notification",
                "परीक्षा अधिसूचना",
                "प्रवेश परीक्षा",
                "परीक्षा",
            ),
            recurring_tokens=("परीक्षा",),
            extensions=(),
        ),
    ),
)


def extension_of(url: str) -> str:
    path = urlsplit(url).path.rsplit("/", 1)[-1]
    return path.rsplit(".", 1)[-1].lower() if "." in path else ""


def _matches(tokens: tuple[str, ...], haystack: str) -> int:
    return len(_matched_tokens(tokens, haystack))


def _matched_tokens(tokens: tuple[str, ...], haystack: str) -> set[str]:
    """Distinct normalised tokens present in ``haystack`` at a word start."""
    matched: set[str] = set()
    for token in tokens:
        key = normalise(token)
        if key and token_pattern(key).search(haystack):
            matched.add(key)
    return matched


def _recurring_matches(tokens: tuple[str, ...], haystack: str, min_count: int) -> int:
    """Distinct tokens occurring at least ``min_count`` times in the sample.

    Counting is prefix-based at a word start on the normalised sample, so
    ``fee`` also counts inside ``fees``: a recurring count is evidence
    of repetition, not of independent vocabulary. Each qualifying token
    contributes once.
    """
    return len(_recurring_tokens(tokens, haystack, min_count))


def _recurring_tokens(tokens: tuple[str, ...], haystack: str, min_count: int) -> set[str]:
    if min_count < 2:
        return set()
    return {
        normalise(token)
        for token in tokens
        if token and len(token_pattern(token).findall(haystack)) >= min_count
    }


def non_programme_shape(
    text_sample: str | None,
    *,
    rules: PlanRules = DEFAULT_RULES,
    cover_chars: int = NON_PROGRAMME_COVER_CHARS,
) -> str | None:
    """The non-programme document shape the cover names, or ``None``.

    Identity is read from the cover area only (the first ``cover_chars`` of the
    sample): a document is what it says it is on its first page, not what a
    body section happens to mention. The shapes are data
    (:data:`DEFAULT_NON_PROGRAMME_SHAPES`) and the returned kind is recorded on
    the plan, so a document that no family can ever classify is an answer about
    the document rather than a family-detection failure.
    """
    cover = normalise((text_sample or "")[:cover_chars])
    if not cover:
        return None
    for rule in rules.non_programme:
        if _matches(rule.tokens, cover):
            return rule.kind
    return None


# --------------------------------------------------------------------- headings
#: Heading-shaped lines are the document's own outline. A sample line counts as
#: a heading when it is short, carries no sentence punctuation, and reads as a
#: label rather than a sentence: ALL-CAPS, numbered (``5. PLACEMENTS``),
#: predominantly capitalised, or a short sentence-case label
#: ("Fee Structure 2025-26"). Sentence connectors disqualify the last shape.
_HEADING_MAX_CHARS = 120
_HEADING_MAX_WORDS = 14
_LABEL_MAX_WORDS = 8
#: Cover-title scan depth: the document-type line sits near the top of the
#: cover; scanning deeper would mistake section headings for identity.
_TITLE_SCAN_HEADING_LINES = 5
_NUMBERED_HEADING = re.compile(r"^\s*(?:\d+(?:\.\d+)*|[a-z]\)|\(?[ivxlc]+\))\s+\S", re.IGNORECASE)
_SENTENCEISH = re.compile(
    r"\b(is|are|was|were|be|been|has|have|had|shall|will|the|this|that)\b", re.IGNORECASE
)
_TRAILING_PUNCTUATION = (".", "!", "?", ";", ",")


def _capitalised_ratio(words: list[str]) -> float:
    if not words:
        return 0.0
    capitalised = sum(1 for word in words if word[:1].isupper() or word[:1].isdigit())
    return capitalised / len(words)


def is_heading_line(line: str) -> bool:
    """True when a raw text line is heading-shaped (document outline, not prose)."""
    text = line.strip()
    if not 2 <= len(text) <= _HEADING_MAX_CHARS:
        return False
    if text.endswith(_TRAILING_PUNCTUATION):
        return False
    words = text.split()
    if not words or len(words) > _HEADING_MAX_WORDS:
        return False
    if text.isupper():
        return True
    if _NUMBERED_HEADING.match(text):
        return True
    if _capitalised_ratio(words) >= 0.6:
        return True
    # A short sentence-case label with no sentence inside ("Fee Structure
    # 2025-26") is still a heading; a wrapped prose fragment is not.
    return (
        len(words) <= _LABEL_MAX_WORDS and words[0][:1].isupper() and not _SENTENCEISH.search(text)
    )


def heading_lines(sample: str | None) -> list[str]:
    """The heading-shaped lines of a bounded sample, in document order."""
    if not sample:
        return []
    return [line for line in sample.splitlines() if is_heading_line(line)]


def title_candidates(sample: str | None) -> list[str]:
    """The first few heading lines of a sample — the cover-page title area.

    Real covers start with the institution name ("Demo Institute of Health
    Sciences") and name the document on a following line ("Annual Report
    2023-24"). The scan is bounded: at most the first five heading lines.
    """
    lines = heading_lines(sample)[:_TITLE_SCAN_HEADING_LINES]
    if lines:
        return lines
    if sample:
        for line in sample.splitlines():
            text = line.strip()
            if text and len(text) <= _HEADING_MAX_CHARS:
                return [text]
    return []


def title_line(sample: str | None, rules: PlanRules | None = None) -> str:
    """The document's title line: the first cover heading that names a family.

    Without rules, the first heading candidate is returned. With rules, the
    first candidate whose text matches a family's heading tokens is the title —
    the line where the document says what it is.
    """
    candidates = title_candidates(sample)
    if not candidates:
        return ""
    if rules is not None:
        for line in candidates:
            key = normalise(line)
            if any(
                rule.heading_tokens and _matches(rule.heading_tokens, key)
                for rule in rules.families
            ):
                return line
    return candidates[0]


def cover_title(
    sample: str | None,
    rules: PlanRules | None = None,
    outline_headings: Sequence[str] | None = None,
) -> str:
    """The document's cover title, tree-aware (W8).

    A tree cover that names a family decides: the section tree's first heading
    is the document's own cover line (a Docling ``title`` item, or the first
    detected heading), and it is at least as reliable as a heading-shaped line
    re-detected from a bounded sample. A tree that names no family (or no tree
    at all) leaves :func:`title_line`'s sample rules unchanged.
    """
    if outline_headings and rules is not None:
        for line in (str(title).strip() for title in outline_headings):
            if not line:
                continue
            key = normalise(line)
            if any(
                rule.heading_tokens and _matches(rule.heading_tokens, key)
                for rule in rules.families
            ):
                return line
    return title_line(sample, rules)


# ------------------------------------------------------------- document scope
#: Credential-shaped programme labels ("B.Sc. MLT", "Bachelor of ...",
#: "Diploma in ..."). Generic education vocabulary, used only to tell a
#: per-programme table from an institution-wide one; it is never a programme
#: name list and never an institution name.
PROGRAMME_LABEL = re.compile(
    r"(?i)\b(?:b|m)\.?\s?(?:sc|a|com|tech|pharm|pt|ot|mlt|mls|ds|nursing|ed|ba|bds|mbbs|arch)\b"
    r"|\b(?:bachelor|master|diploma|post[ -]?graduate|under[ -]?graduate|ph\.?\s?d)\b"
)
_NUMERIC_TOKEN = re.compile(r"\d")

DocumentScope = Literal["institution", "multi_programme", "programme"]


def programme_table_rows(sample: str | None) -> int:
    """Distinct lines pairing a programme label with a printed number.

    One such line is a programme row of a table (a fee, a seat count, a
    placement figure). Several of them mean the document is a multi-programme
    table, so a family that cannot attribute a value to one programme cannot
    honestly extract it from this document.
    """
    rows: set[str] = set()
    for line in (sample or "").splitlines():
        if PROGRAMME_LABEL.search(line) and _NUMERIC_TOKEN.search(line):
            key = normalise(line)
            if key:
                rows.add(key)
    return len(rows)


def document_scope(
    text_sample: str | None,
    *,
    rules: PlanRules = DEFAULT_RULES,
    outline_headings: Sequence[str] | None = None,
) -> DocumentScope:
    """Classify a document's own scope from its cover identity (content only).

    ``institution`` when the cover/title area names an institution-level report
    (NIRF, IQAC, annual report, AQAR, SSR, self-study); ``multi_programme``
    when it announces a prospectus/admission brochure; ``programme``
    otherwise. The cover is the authority: a body mention of "annual report"
    inside a placement report must not re-scope it.
    """
    sample = text_sample or ""
    if not sample.strip():
        return "programme"
    candidates = title_candidates(sample)
    if outline_headings:
        candidates = [str(title) for title in outline_headings if str(title).strip()] + candidates
    cover = normalise(" ".join(candidates))
    if any(normalise(token) in cover for token in rules.scope.institution_identity if token):
        return "institution"
    if any(normalise(token) in cover for token in rules.scope.multi_programme_identity if token):
        return "multi_programme"
    return "programme"


# ------------------------------------------------------------- prospectus shape
#: Identity vocabulary: a prospectus announces itself on its cover. Bare
#: "brochure" is too generic (a placement brochure is a placement_report), so
#: only the admission shapes count.
_PROSPECTUS_IDENTITY_TOKENS = (
    "prospectus",
    "admission brochure",
    "admissions brochure",
    "admission brochure & fees",
)
#: Lines that carry one of these words *and* an amount are fee-table rows.
_FEE_ROW_VOCABULARY = ("fee", "fees", "tuition")
#: Lines that carry one of these words *and* a number are intake-table rows.
_INTAKE_ROW_VOCABULARY = ("seat", "seats", "intake", "sanctioned")
_AMOUNT = re.compile(
    r"(?:rs\.?|inr|₹|rupees)\s*[\d(]|\d{1,3}(?:,\d{3})+|\b\d{3,7}\b", re.IGNORECASE
)
_NUMBER = re.compile(r"\b\d{1,4}\b")


def _table_rows(sample: str, vocabulary: tuple[str, ...], value: re.Pattern[str]) -> int:
    """Count tabular-looking rows: vocabulary word and an amount/number per line."""
    rows = 0
    for line in sample.splitlines():
        lowered = line.lower()
        if any(word in lowered for word in vocabulary) and value.search(line):
            rows += 1
    return rows


@dataclass(frozen=True)
class ShapeResolution:
    """The outcome of the prospectus shape chain (never a bare ``prospectus``)."""

    family: str
    confidence: float
    via: str
    identity: tuple[str, ...]
    fee_rows: int = 0
    intake_rows: int = 0


def resolve_prospectus_shape(
    *,
    url: str = "",
    anchor_text: str | None = None,
    text_sample: str | None = None,
    rules: PlanRules = DEFAULT_RULES,
    table_min_rows: int | None = None,
) -> ShapeResolution | None:
    """Resolve a prospectus / admission brochure into a real extraction family.

    Fires only on cover-page identity (title or heading lines of a non-empty
    text sample): a URL that merely contains "prospectus" is Phase A deferral
    territory, not a classification. The chain is the spec'd precedence:

    fee table rows >= ``table_min_rows`` → ``fee_structure``; else intake table
    rows → ``seat_matrix``; else no resolution at all (the document is left to
    the ordinary text rules, and abstains if they are silent). Fee-table
    evidence is ignored when the fee family's text veto fires (the
    administrative-fee case).
    """
    sample = text_sample or ""
    if not sample.strip():
        return None
    heading_key = normalise(" ".join(heading_lines(sample)))
    # Identity is cover evidence only: the first heading-shaped lines. The
    # prose fallback of :func:`title_candidates` must not apply — a body
    # sentence mentioning "prospectus" is not a prospectus.
    cover_lines = heading_lines(sample)[:_TITLE_SCAN_HEADING_LINES]
    first_heading_key = normalise(cover_lines[0]) if cover_lines else ""
    text_key = normalise(sample)
    weights = rules.weights
    min_rows = weights.table_min_rows if table_min_rows is None else table_min_rows

    identity: list[str] = []
    if any(token in first_heading_key for token in _PROSPECTUS_IDENTITY_TOKENS):
        identity.append("title")
    elif any(token in heading_key for token in _PROSPECTUS_IDENTITY_TOKENS):
        identity.append("heading")
    if not identity:
        return None

    fee_rule = next((rule for rule in rules.families if rule.family == "fee_structure"), None)
    vetoed = False
    if fee_rule is not None:
        vetoed = bool(_matches(fee_rule.negative_text_tokens, text_key))

    fee_rows = 0 if vetoed else _table_rows(sample, _FEE_ROW_VOCABULARY, _AMOUNT)
    intake_rows = _table_rows(sample, _INTAKE_ROW_VOCABULARY, _NUMBER)
    if fee_rows >= min_rows:
        family, via = "fee_structure", "fee_table"
    elif intake_rows >= min_rows:
        family, via = "seat_matrix", "intake_table"
    else:
        # Identity alone is not a family. A prospectus whose own tables name
        # neither fees nor intake is left to the ordinary text rules: they may
        # still find a real family, and if they do not the document abstains.
        # A default branch here used to hand out ``curriculum`` with a
        # confident score for a document that had said nothing.
        return None

    confidence = weights.shape_identity + weights.shape_table
    if "title" in identity:
        confidence += weights.title
    confidence = round(min(1.0, confidence), 6)
    return ShapeResolution(
        family=family,
        confidence=confidence,
        via=via,
        identity=tuple(identity),
        fee_rows=fee_rows,
        intake_rows=intake_rows,
    )


@dataclass(frozen=True)
class NirfPlacementShape:
    """A NIRF institute data sheet whose body is a placement/higher-studies table.

    NIRF data sheets are institution reports, but their extractable content is
    often placement: "Placement & Higher Studies", "Median salary of placed
    graduates", "No. of students placed". The cover names the ranking framework,
    which the accreditation family also claims, so without this explicit shape
    the title channel decides accreditation and the placement table is never
    extracted.
    """

    family: str
    confidence: float
    via: str
    identity: tuple[str, ...]
    metric_tokens: tuple[str, ...]


#: Identity vocabulary of a NIRF data sheet (URL, anchor or cover title).
_NIRF_SHEET_IDENTITY_TOKENS = (
    "nirf",
    "national institutional ranking framework",
    "india rankings",
)
#: What a real placement/higher-studies section prints. Two distinct tokens are
#: the floor: "placement details are enclosed" alone is a mention, not a table.
_NIRF_PLACEMENT_METRIC_TOKENS = (
    "placement",
    "higher studies",
    "median salary",
    "students placed",
    "no. of students placed",
    "recruiters",
)


def resolve_nirf_placement_shape(
    *,
    url: str = "",
    anchor_text: str | None = None,
    text_sample: str | None = None,
    rules: PlanRules = DEFAULT_RULES,
    min_metrics: int = 2,
) -> NirfPlacementShape | None:
    """Resolve a NIRF institute data sheet to ``placement_report`` by its body.

    Identity is read from the URL/anchor or the cover title only (a body mention
    of NIRF inside an annual report is not identity), and the body must print at
    least ``min_metrics`` distinct placement/higher-studies metric tokens. A
    NIRF submission that merely says "placement details are enclosed" keeps its
    accreditation family.
    """
    sample = text_sample or ""
    if not sample.strip():
        return None
    cover_key = normalise(" ".join(title_candidates(sample)))
    identity_key = normalise(f"{url} {anchor_text or ''} {cover_key}")
    identity = tuple(
        token for token in _NIRF_SHEET_IDENTITY_TOKENS if normalise(token) in identity_key
    )
    if not identity:
        return None
    metrics = tuple(sorted(_matched_tokens(_NIRF_PLACEMENT_METRIC_TOKENS, normalise(sample))))
    if len(metrics) < min_metrics:
        return None
    # Same confidence arithmetic as the prospectus chain: identity plus the
    # table that resolved it, with the cover-title bonus when NIRF is printed
    # in the cover area rather than only in the URL.
    in_cover = any(normalise(token) in cover_key for token in identity)
    confidence = rules.weights.shape_identity + rules.weights.shape_table
    if in_cover:
        confidence += rules.weights.title
    return NirfPlacementShape(
        family="placement_report",
        confidence=round(min(1.0, confidence), 6),
        via="placement_metrics",
        identity=identity,
        metric_tokens=metrics,
    )


@dataclass(frozen=True)
class FamilyScore:
    family: str
    score: float
    signals: dict[str, int]


def _rule_negatives(rule: FamilyRule) -> dict[str, tuple[str, ...]]:
    """Negative tokens per signal channel; tokens are normalised per match."""
    return {
        "url": rule.negative_url_tokens,
        "anchor": rule.negative_anchor_tokens,
        "text": rule.negative_text_tokens,
    }


def score_families(
    *,
    url: str = "",
    anchor_text: str | None = None,
    text_sample: str | None = None,
    rules: PlanRules = DEFAULT_RULES,
    recurring_min: int | None = None,
    outline_headings: Sequence[str] | None = None,
) -> list[FamilyScore]:
    """Rank every configured family against one document. Deterministic order.

    ``outline_headings`` (W8) are the document's heading titles from the
    persisted section tree. They join the sample's heading-shaped lines in the
    ``heading`` channel and are tried first as cover ``title`` candidates: a
    document whose tree says "Annual Report 2023-24" names itself even when the
    bounded T0 sample missed the cover line. When ``None`` (or empty) the
    scoring is byte-identical to the pre-W8 behaviour — precedence is
    unchanged (registry-declared family > text evidence > filename hints).
    """
    weights = rules.weights
    url_key = normalise(f"{urlsplit(url).path} {urlsplit(url).query}")
    anchor_key = normalise(anchor_text)
    text_key = normalise(text_sample)
    extension = extension_of(url)
    sample = text_sample or ""
    headings = heading_lines(sample)
    if outline_headings:
        headings = [str(title) for title in outline_headings if str(title).strip()] + headings
    title_key = normalise(cover_title(sample, rules, outline_headings)) if sample.strip() else ""
    heading_key = normalise(" ".join(headings))
    recurring_floor = weights.recurring_min if recurring_min is None else recurring_min
    haystacks = {"url": url_key, "anchor": anchor_key, "text": text_key}

    scores: list[FamilyScore] = []
    for rule in rules.families:
        channels = {
            "url": _matched_tokens(rule.url_tokens, url_key),
            "anchor": _matched_tokens(rule.anchor_tokens, anchor_key),
            "extension": {f"extension:{extension}"}
            if extension and extension in rule.extensions
            else set(),
            "text": _matched_tokens(rule.text_tokens, text_key),
            "heading": _matched_tokens(rule.heading_tokens, heading_key),
            "recurring": _recurring_tokens(rule.recurring_tokens, text_key, recurring_floor),
            "title": _matched_tokens(rule.heading_tokens, title_key),
        }
        signals = {channel: len(found) for channel, found in channels.items()}
        # A negative-context phrase cancels the vote of the channel it appears
        # in; the veto itself stays visible in the signals for the run ledger.
        negatives = _rule_negatives(rule)
        for channel, tokens in negatives.items():
            hits = _matches(tokens, haystacks[channel]) if tokens else 0
            if hits:
                signals[f"{channel}_vetoed"] = hits
                signals[channel] = 0
                channels[channel] = set()
        # A veto in the text sample cancels every text-derived channel: the
        # administrative-fee cover names "Fee Details" and "Annual fee" while
        # never being a student fee structure.
        if signals.get("text_vetoed"):
            for channel in ("heading", "recurring", "title"):
                if signals[channel]:
                    signals[channel] = 0
                    channels[channel] = set()
        # One signal per distinct token: the same word seen through the URL and
        # the cover is one piece of evidence, not two.
        signals["independent_tokens"] = len(set().union(*channels.values()))
        score = (
            signals["url"] * weights.url
            + signals["anchor"] * weights.anchor
            + signals["extension"] * weights.extension
            + signals["text"] * weights.text
            + signals["heading"] * weights.text_heading
            + signals["recurring"] * weights.text_recurring
            + signals["title"] * weights.title
        )
        scores.append(
            FamilyScore(family=rule.family, score=round(min(1.0, score), 6), signals=signals)
        )
    return sorted(scores, key=lambda item: (-item.score, item.family))


def _annotate_winner(
    winner: FamilyScore, ranked: list[FamilyScore], signals: dict[str, int]
) -> None:
    """Record the runner-up and the annual-report placement hint on a winner."""
    runner_up = next((item for item in ranked if item.family != winner.family), None)
    if runner_up is not None:
        signals["runner_up_family_score"] = round(runner_up.score, 6)
    if winner.family == "accreditation":
        placement = next((item for item in ranked if item.family == "placement_report"), None)
        if placement is not None and placement.score > 0:
            signals["secondary_hint"] = 1
            signals["secondary_hint_family_score"] = round(placement.score, 6)


def detect_family(
    *,
    url: str = "",
    anchor_text: str | None = None,
    text_sample: str | None = None,
    rules: PlanRules = DEFAULT_RULES,
    min_score: float | None = None,
    margin: float | None = None,
    min_independent_signals: int | None = None,
    recurring_min: int | None = None,
    table_min_rows: int | None = None,
    outline_headings: Sequence[str] | None = None,
) -> tuple[str | None, float, dict[str, int], str | None]:
    """Return ``(family, confidence, signals, abstain_reason)``.

    Resolution order is explicit: registry-declared family is handled by the
    planner, so this function only answers the heuristic question. A prospectus
    cover resolves through its own shape chain; a cover that names exactly one
    family (``Annual Report``, ``Fee Structure``) decides the document outright;
    a winner with fewer than ``min_independent_signals`` distinct matched tokens
    is refused; a tie or a thin margin is ``ambiguous_family``; no winner is
    ``family_undetected``.

    ``min_score`` / ``margin`` / ``min_independent_signals`` / ``recurring_min``
    / ``table_min_rows`` let :mod:`fmd.plan.planner` apply the registry's
    per-phase thresholds without forking the rule set. They default to the rule
    weights so standalone callers (tests, fixtures) stay deterministic.
    ``outline_headings`` (W8) feed the persisted section tree's heading titles
    into the heading/title channels; ``None`` keeps the pre-W8 behaviour
    byte-identical.
    """
    weights = rules.weights
    floor = weights.min_score if min_score is None else min_score
    separation = weights.margin if margin is None else margin
    required = (
        weights.min_independent_signals
        if min_independent_signals is None
        else min_independent_signals
    )
    ranked = [
        item
        for item in score_families(
            url=url,
            anchor_text=anchor_text,
            text_sample=text_sample,
            rules=rules,
            recurring_min=recurring_min,
            outline_headings=outline_headings,
        )
        if item.score > 0
    ]

    shape = resolve_prospectus_shape(
        url=url,
        anchor_text=anchor_text,
        text_sample=text_sample,
        rules=rules,
        table_min_rows=table_min_rows,
    )
    if shape is not None:
        signals: dict[str, int] = {
            "prospectus_identity": len(shape.identity),
            "prospectus_fee_table_rows": shape.fee_rows,
            "prospectus_intake_table_rows": shape.intake_rows,
            # Identity plus the table that resolved it: two independent facts.
            "independent_tokens": len(shape.identity) + 1,
        }
        if ranked:
            signals["best_score"] = round(ranked[0].score, 6)
        return shape.family, shape.confidence, signals, None

    nirf_shape = resolve_nirf_placement_shape(
        url=url,
        anchor_text=anchor_text,
        text_sample=text_sample,
        rules=rules,
    )
    if nirf_shape is not None:
        signals = {
            "nirf_identity": len(nirf_shape.identity),
            "nirf_placement_metrics": len(nirf_shape.metric_tokens),
            # Identity plus the metrics that resolved it: independent facts.
            "independent_tokens": len(nirf_shape.identity) + len(nirf_shape.metric_tokens),
        }
        if ranked:
            signals["best_score"] = round(ranked[0].score, 6)
        return nirf_shape.family, nirf_shape.confidence, signals, None

    if not ranked:
        return None, 0.0, {}, "family_undetected"

    best = ranked[0]
    runner_up = ranked[1].score if len(ranked) > 1 else 0.0
    if best.score < floor:
        return None, best.score, dict(best.signals), "family_undetected"

    # One keyword is not a family. The same token seen through two channels is
    # still one signal (see score_families), so this is a floor on distinct
    # evidence, not on channel count. It applies when a document's own text (or
    # persisted outline) is being judged; a URL/anchor discovery hint is not a
    # document decision and is re-read once text arrives.
    required_here = required if (text_sample or outline_headings) else 1
    if int(best.signals.get("independent_tokens", 0)) < required_here:
        signals = dict(best.signals)
        signals["required_independent_signals"] = required_here
        return None, round(best.score, 6), signals, "ambiguous_family"

    # Cover-page identity: exactly one family is named by the title line. The
    # document said what it is; body-table noise cannot tie that decision.
    title_families = [item.family for item in ranked if item.signals.get("title", 0) > 0]
    if len(title_families) == 1 and best.score >= floor:
        decisive = next(item for item in ranked if item.family == title_families[0])
        if int(decisive.signals.get("independent_tokens", 0)) >= required_here:
            signals = dict(best.signals)
            signals["title_decisive"] = 1
            _annotate_winner(decisive, ranked, signals)
            return decisive.family, decisive.score, signals, None

    if len(ranked) > 1 and best.score - runner_up < separation:
        signals = dict(best.signals)
        signals["runner_up_family_score"] = round(runner_up, 6)
        return None, round(best.score, 6), signals, "ambiguous_family"

    signals = dict(best.signals)
    _annotate_winner(best, ranked, signals)
    return best.family, best.score, signals, None
