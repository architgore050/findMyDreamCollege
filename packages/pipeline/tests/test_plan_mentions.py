"""Mention-shape tests for entity linking (fmd.plan.mentions).

Offline: plain text in, candidate strings out. The shape rules exist because a
sentence that happens to contain an institution word ("All concerned Affliated
Colleges RUHs, Jaipur.") used to enter ER as if it were a name and could make a
document ambiguous.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from fmd.er.config import Lexicon
from fmd.plan.mentions import collect_mentions

LEXICON = Lexicon.default()


def _mentions(text: str, **kwargs) -> list[str]:
    return collect_mentions(SimpleNamespace(id=1), text_sample=text, lexicon=LEXICON, **kwargs)


@pytest.mark.parametrize(
    "line",
    [
        # The observed junk: a routing line, not a letterhead.
        "All concerned Affliated Colleges RUHs, Jaipur.",
        "The Institute maintained its accreditation status. The Internal",
        "The Institute offered three undergraduate programmes during the",
        "The amount shall be paid by the institution seeking recognition.",
        "Continuation of recognition of the institution for 2025-26.",
        "The Institute celebrated its Annual Day on 2025-03-21. The Chief",
        "the Institute during the year under report.",
        "binding on the affiliating university for the current admission year.",
    ],
)
def test_sentence_lines_are_not_mentions(line: str) -> None:
    assert _mentions(line) == []


@pytest.mark.parametrize(
    "line",
    [
        "Demo Institute of Health Sciences",
        "Rajasthan University Of Health Sciences",
        "RAJASTHAN UNIVERSITY OF HEALTH SCIENCES",
        "Dr. B. R. Ambedkar Medical College",
        "St. John's Medical College, Bengaluru",
        "Bharati Vidyapeeth (Deemed to be University) Medical College",
    ],
)
def test_real_names_survive_mixed_and_upper_case(line: str) -> None:
    assert _mentions(line) == [line]


def test_leading_numbering_is_stripped_from_the_name() -> None:
    text = "1. Demo Institute of Health Sciences\n(2) Demo University of Health Sciences"

    assert _mentions(text) == [
        "Demo Institute of Health Sciences",
        "Demo University of Health Sciences",
    ]


def test_marker_matches_a_whole_word_only() -> None:
    # "Colleges" is not the "college" marker: the line is prose about colleges.
    assert _mentions("All concerned Affliated Colleges RUHs, Jaipur") == []


def test_uppercase_letterhead_is_a_mention() -> None:
    mentions = _mentions("RAJASTHAN UNIVERSITY OF HEALTH SCIENCES\nOffice Order\n")

    assert mentions == ["RAJASTHAN UNIVERSITY OF HEALTH SCIENCES"]


def test_mixed_case_variants_dedupe_to_one_mention() -> None:
    mentions = _mentions(
        "Rajasthan University Of Health Sciences\nRAJASTHAN UNIVERSITY OF HEALTH SCIENCES\n"
    )

    assert mentions == ["Rajasthan University Of Health Sciences"]
