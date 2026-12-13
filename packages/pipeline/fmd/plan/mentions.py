"""Name mentions for entity linking, mined from a document's own surface.

Brief §10: aliases discovered in headers/footers are high value. This module
finds *candidate strings*, never entity ids. It is deliberately conservative:

* an HTML ``<title>`` / heading is always a candidate;
* a plain-text line is a candidate only when it contains one of the generic
  institution markers the ER lexicon already publishes (``config/er.yaml``),
  so no institution or state vocabulary is hardcoded here;
* a line with an implausible shape (too short, too long, too many words, a
  sentence rather than a name) is dropped rather than truncated, because a
  truncated name is a wrong mention.

Only the text window the caller supplies is read (the planner bounds it): entity
linking needs the identity lines, not the whole PDF, but an institution named
past the cover page is still a mention.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from fmd.er.config import Lexicon

_TAG = re.compile(r"<[^>]+>")
_HEADING = re.compile(r"<(title|h1|h2|h3)\b[^>]*>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_SPACE = re.compile(r"\s+")
_PUNCT = " \t,;:|-–—·"
# A leading list/section number ("1.", "2)", "(3)") is not part of a name.
_ENUMERATION = re.compile(r"^\s*(?:\(?\d{1,3}[.)]|[-•*])\s+")
# A name does not end like a sentence and does not contain one sentence after
# another ("... status. The Internal ...").
_SENTENCE_END = re.compile(r"[.;:!?]\s*$")
_SENTENCE_BREAK = re.compile(r"(?:[a-z]{3}|\d)[.!?]\s+\S")

DEFAULT_MAX_MENTIONS = 8
MAX_MENTION_WORDS = 14
MAX_MENTION_CHARS = 160


def _clean(value: str) -> str:
    text = _TAG.sub(" ", value)
    text = text.replace("&amp;", "&").replace("&nbsp;", " ").replace("&#39;", "'")
    text = _SPACE.sub(" ", text).strip(_PUNCT)
    return _ENUMERATION.sub("", text, count=1)


def _markers(lexicon: Lexicon) -> tuple[str, ...]:
    return tuple(phrase.lower() for phrase in lexicon.legal_phrases if phrase.strip())


def _contains_marker(lowered: str, markers: tuple[str, ...]) -> bool:
    """A marker matches as a whole phrase, never inside a longer word.

    "Affiliated Colleges" is not the "college" marker: the plural word is a
    sentence about colleges, not an institution name.
    """
    return any(re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", lowered) for marker in markers)


def _name_shaped(words: list[str], lexicon: Lexicon) -> bool:
    """The line is name-shaped: at most one lowercase non-connector word.

    A capitalised word (or an uncased script / acronym / number) is name-like;
    connectors such as "of" and "and" are expected inside names. Lowercase
    words like "concerned", "offered", "will", "be" or "held" mark prose, so a
    line with more than one of them is a sentence, not a name. One is
    tolerated for parenthetical boilerplate ("(Deemed to be University)").
    """
    connectors = lexicon.stopwords | {"&"}
    cased = [word for word in words if any(char.isalpha() for char in word)]
    if not cased:
        return False
    shaped = sum(
        1
        for word in cased
        if word.strip(".,;:()[]'\"-–—").casefold() in connectors or not word.islower()
    )
    return len(cased) - shaped <= 1 and shaped * 2 >= len(cased)


def _plausible(text: str, markers: tuple[str, ...], lexicon: Lexicon) -> bool:
    if not text or len(text) > MAX_MENTION_CHARS:
        return False
    words = text.split()
    if not 2 <= len(words) <= MAX_MENTION_WORDS:
        return False
    if text[0].islower():
        # A line that begins like a sentence is one.
        return False
    if _SENTENCE_END.search(text) or _SENTENCE_BREAK.search(text):
        return False
    if not _contains_marker(text.lower(), markers):
        return False
    return _name_shaped(words, lexicon)


def _lines(text: str | None) -> list[str]:
    if not text:
        return []
    return [line for line in text.splitlines() if line.strip()]


def collect_mentions(
    document: object,
    *,
    text_sample: str | None = None,
    anchor_text: str | None = None,
    lexicon: Lexicon | None = None,
    max_chars: int | None = None,
    max_mentions: int = DEFAULT_MAX_MENTIONS,
    normalise: Callable[[str], str] | None = None,
) -> list[str]:
    """Ordered, de-duplicated name mentions found on a document's surface.

    ``max_chars`` is an optional extra cap; by default the whole supplied text
    window is read, so the window is the caller's policy (the planner's), not a
    second hardcoded limit here.
    """
    lex = lexicon or Lexicon.default()
    markers = _markers(lex)
    text = text_sample or ""
    sample = text if max_chars is None else text[:max_chars]
    key_of = normalise or (lambda value: value.lower())

    candidates: list[str] = []
    if anchor_text:
        candidates.extend(_clean(part) for part in anchor_text.splitlines())

    for match in _HEADING.finditer(sample):
        candidates.append(_clean(match.group(2)))
    for line in _lines(_TAG.sub("\n", sample)):
        candidates.append(_clean(line))

    seen: set[str] = set()
    mentions: list[str] = []
    for candidate in candidates:
        if not _plausible(candidate, markers, lex):
            continue
        key = key_of(candidate)
        if key in seen:
            continue
        seen.add(key)
        mentions.append(candidate)
        if len(mentions) >= max_mentions:
            break
    return mentions
