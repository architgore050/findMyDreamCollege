"""Link classification and scoring shared by the crawl-style adapters.

Every heuristic here is deterministic and registry-driven: the document
extensions, filename patterns, anchor-text patterns, navigation patterns and
skip patterns all come from ``config/sources.yaml``. Nothing about a host, a
college, a state or a file name is hardcoded (invariant 7).

The three outcomes are deliberately boring:

``document``  a URL whose *format* is a document we snapshot (pdf/xlsx/...);
``navigate``  a URL worth one more crawl hop, and nothing else;
``skip``      a hard no: ``javascript:``/``mailto:``/``tel:``/fragment-only,
              login/registration walls, archives, images, executables.

Scoring only orders work. It never turns a page into evidence and it never
promotes a non-document to a document.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from fmd.config.models import UrlPriorityConfig

from fmd.adapters.base import SourceUnavailable
from fmd.fetch.politeness import registrable_domain

# Schemes we will ever follow. Anything else (javascript:, mailto:, tel:, data:)
# is a hard skip before any network call.
_HTTP_SCHEMES: frozenset[str] = frozenset({"", "http", "https"})

# Multi-part suffixes are compared on the full filename, not ``Path.suffix``.
_MULTI_SUFFIXES: tuple[str, ...] = (".tar.gz", ".tar.bz2", ".pdf.zip")


@dataclass(frozen=True)
class LinkDecision:
    """One classified anchor. ``score`` only orders a crawl queue."""

    url: str
    text: str
    kind: str
    score: int
    reason: str


def _suffix(path: str) -> str:
    lowered = path.lower()
    for suffix in _MULTI_SUFFIXES:
        if lowered.endswith(suffix):
            return suffix
    tail = lowered.rsplit("/", 1)[-1]
    if "." not in tail:
        return ""
    return "." + tail.rsplit(".", 1)[-1]


def _patterns(values: Iterable[str] | None) -> list[re.Pattern[str]]:
    return [re.compile(value) for value in (values or []) if value]


def _matches_any(patterns: Sequence[re.Pattern[str]], value: str) -> bool:
    return any(pattern.search(value) for pattern in patterns)


@lru_cache(maxsize=8)
def _compiled(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern) for pattern in patterns if pattern)


@lru_cache(maxsize=1)
def registry_reject_patterns() -> tuple[str, ...]:
    """``config/sources.yaml:url_reject_patterns`` (process-cached).

    The registry is the only source of these filters: a missing/invalid registry
    raises (invariant 11, fail fast) instead of silently crawling without them.
    """
    from fmd.config import get_registry

    return tuple(get_registry().sources.url_reject_patterns or ())


def is_rejected_url(url: str, patterns: Iterable[str] = ()) -> bool:
    """True when a discovered URL is an obvious placeholder or dated stale path."""
    target = (url or "").strip()
    if not target:
        return True
    return _matches_any(_compiled(tuple(patterns)), target)


def filter_stale_refs(
    refs: Iterable[Any], patterns: Iterable[str] = ()
) -> tuple[list[Any], list[Any]]:
    """Partition refs into ``(keep, rejected)`` using registry patterns only."""
    kept: list[Any] = []
    rejected: list[Any] = []
    for ref in refs:
        url = str(getattr(ref, "url", "") or "")
        (rejected if is_rejected_url(url, patterns) else kept).append(ref)
    return kept, rejected


_WORD_SPLIT = re.compile(r"[^a-z0-9]+")


def _path_words(value: str) -> tuple[str, ...]:
    """Lowercase path/token words; separators (``/ - _ .``) split them."""
    return tuple(part for part in _WORD_SPLIT.split(value.lower()) if part)


def _token_matches(token: str, words: tuple[str, ...]) -> bool:
    """True when ``token`` matches a run of whole path words.

    Words are compared exactly after separator/case normalisation, and a
    multi-word token must match consecutive words (``medical-lab`` covers
    ``medical_lab``). Variants are registry data (``seat`` and ``seats`` are
    both listed), so nothing about a word is guessed in code: ``fee`` never
    matches ``feedback`` and ``mlt`` never matches ``bmlt``.
    """
    wanted = _path_words(token)
    if not wanted or len(wanted) > len(words):
        return False
    for start in range(len(words) - len(wanted) + 1):
        run = words[start : start + len(wanted)]
        if all(part == word for part, word in zip(wanted, run, strict=True)):
            return True
    return False


def url_priority(url: str, config: UrlPriorityConfig | None = None) -> int:
    """Registry-driven ordering hint for one URL (higher = sooner).

    This is the single definition shared by the crawl frontier (the ``priority``
    column the claim query orders on) and the institution-site BFS (the heap
    key). ``config`` defaults to ``config/sources.yaml:url_priority``; tests may
    pass an explicit value instead of reloading the registry.

    Tokens match whole path words, never a fragment inside a word: ``seat``
    matches only ``seat`` (``seats`` is a separate registry token), and
    ``fee`` never covers ``feedback``. Each band contributes its weight at most
    once; a URL matching both bands sums them, so an ambiguous URL ("hostel fee
    structure") stays neutral.
    """
    if config is None:
        from fmd.config import get_registry

        config = get_registry().sources.url_priority
    try:
        path = urlsplit(url or "").path
    except ValueError:
        # A malformed URL is data, not a system failure; it carries no signal.
        return 0
    words = _path_words(path)
    if not words:
        return 0
    score = 0
    if any(_token_matches(token, words) for token in config.high_tokens):
        score += int(config.high_weight)
    if any(_token_matches(token, words) for token in config.low_tokens):
        score += int(config.low_weight)
    return score


def url_priority_band(score: int) -> str:
    """``high`` / ``neutral`` / ``low`` for one :func:`url_priority` score."""
    if score > 0:
        return "high"
    if score < 0:
        return "low"
    return "neutral"


def classify_link(
    href: str,
    text: str,
    *,
    document_extensions: Sequence[str] = (".pdf",),
    page_extensions: Sequence[str] = (".html", ".htm", ".php", ".aspx", ".jsp"),
    document_patterns: Sequence[str] = (),
    anchor_patterns: Sequence[str] = (),
    navigate_patterns: Sequence[str] = (),
    skip_patterns: Sequence[str] = (),
    reject_patterns: Sequence[str] = (),
) -> LinkDecision | None:
    """Classify one resolved-or-relative anchor.

    Returns ``None`` for a hard skip (empty href, non-HTTP scheme, login wall,
    archive/image/executable, a registry-rejected placeholder/stale path, or a
    link with no document and no navigation signal). The adapter never fetches
    a skipped URL.
    """
    href = (href or "").strip()
    text = (text or "").strip()
    if not href or is_rejected_url(href, reject_patterns):
        return None

    parts = urlsplit(href)
    scheme = parts.scheme.lower()
    if scheme not in _HTTP_SCHEMES:
        return None
    # A bare "#section" or a query-only link resolves to the same page.
    path = parts.path
    if not path and not parts.netloc:
        return None

    lowered_path = path.lower()
    skip = _patterns(skip_patterns)
    if skip and (_matches_any(skip, href) or _matches_any(skip, text)):
        return None

    documents = [suffix.lower() for suffix in document_extensions]
    pages = [suffix.lower() for suffix in page_extensions]
    suffix = _suffix(lowered_path)

    doc_patterns = _patterns(document_patterns)
    anchor_match = _matches_any(_patterns(anchor_patterns), text)
    filename_match = _matches_any(doc_patterns, lowered_path)

    if suffix in documents:
        score = 10
        if filename_match:
            score += 5
        if anchor_match:
            score += 5
        return LinkDecision(href, text, "document", score, "document_extension")

    # Any other explicit file suffix is a hard skip unless it is a page we can
    # parse (a .php listing is still a page; a .zip is never a document).
    if suffix and suffix not in pages:
        return None

    nav_patterns = _patterns(navigate_patterns)
    nav_match = _matches_any(nav_patterns, lowered_path) or _matches_any(nav_patterns, text)
    score = 0
    if nav_match:
        score += 5
    if anchor_match:
        score += 3
    if filename_match:
        score += 2
    if score <= 0:
        return None
    return LinkDecision(href, text, "navigate", score, "navigation_signal")


def rank_decisions(decisions: Iterable[LinkDecision]) -> list[LinkDecision]:
    """Stable, deterministic order: score desc, then URL asc."""
    return sorted(decisions, key=lambda item: (-item.score, item.url))


def same_site(first: str, second: str) -> bool:
    """True when two URLs share a registrable domain (``ac.in`` aware).

    A malformed URL is data, not a system failure: it is never the same site.
    A missing ``tldextract`` is a deployment failure and propagates.
    """
    try:
        return registrable_domain(first) == registrable_domain(second)
    except ValueError:  # urlsplit rejects the URL: not a site we can follow
        return False


def js_shell_signals(
    text: str,
    *,
    markers: Sequence[str] = (),
    min_anchors: int = 1,
) -> str | None:
    """Return a reason when a page looks like a client-rendered shell.

    A JavaScript shell is not a parse failure: the payload simply is not in the
    bytes we fetched. Parsing the chrome would invent a college list, so the
    adapter abstains with this reason instead.
    """
    lowered = text.lower()
    if markers and all(marker.lower() in lowered for marker in markers):
        anchor_count = lowered.count("<a ")
        if anchor_count < min_anchors:
            return "js_shell"
    return None


def require_param(value: object, *, name: str, source_id: str) -> object:
    """Registry parameters are mandatory; guessing a URL is a bug."""
    if value is None or value == "" or value == [] or value == {}:
        raise SourceUnavailable(
            "missing_registry_param",
            detail=f"{source_id} needs params.{name}",
        )
    return value
