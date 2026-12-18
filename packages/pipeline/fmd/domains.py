"""Host matching shared by the institution graph, the crawler and the planner.

The same institution is written with different hosts depending on who wrote the
row: the inventory publishes the seed host it found (``www.ruhsraj.org``) while
the crawl stores the registrable domain it actually visited
(``ruhsraj.org``). Comparing the two strings directly loses the link, so both
sides are reduced the same way - lower case, no trailing dot, no seed prefix
(``www.``) - and compared on whole host labels only: a suffix match must
consume complete labels, so ``evilsite-ruhsraj.org`` never belongs to
``ruhsraj.org`` and ``ruhsraj.org.evil.com`` never belongs to ``ruhsraj.org``.

This module is the one implementation of that rule. The repository uses it to
answer "which entity owns this host", the planner uses it for state/city
context and the soft entity hint, and the crawler uses it to attribute refs to
the institution-domain queue.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

#: Prefix the inventory prints on a seed host that names the same site.
_SEED_PREFIX = "www."


def document_host(document: Any) -> str | None:
    """The host a document row was served from: stored domain, else URL host.

    ``documents.domain`` is the registrable domain the crawl visited; older or
    hand-written rows may lack it, so the URL is the honest fallback. This is
    the one place the rule lives: the planner's institution hint and the
    entity-hint backfill must match the same host.
    """
    host = getattr(document, "domain", None)
    if not host:
        host = urlsplit(str(getattr(document, "url", "") or "")).hostname
    return str(host) if host else None


def normalise_host(host: str | None) -> str:
    """Lower case, no trailing dot, no seed prefix - the comparable host."""
    value = str(host or "").strip().lower().rstrip(".")
    return value.removeprefix(_SEED_PREFIX)


def host_matches(host: str | None, domain: str | None) -> bool:
    """Whether ``host`` is ``domain`` or a subdomain of it, on whole labels."""
    left, right = normalise_host(host), normalise_host(domain)
    if not left or not right:
        return False
    return left == right or left.endswith("." + right)


def label_suffixes(host: str | None) -> list[str]:
    """Every whole-label suffix of a normalised host, longest first.

    ``files.ruhsraj.org`` -> ``["files.ruhsraj.org", "ruhsraj.org", "org"]``.
    Callers use it to look stored domains up by exact key instead of scanning
    every row.
    """
    labels = [label for label in normalise_host(host).split(".") if label]
    return [".".join(labels[index:]) for index in range(len(labels))]


def seed_variants(host: str | None) -> list[str]:
    """Every stored spelling a matching row may carry for ``host``.

    The queue stores the host the inventory printed, which may keep the seed
    prefix (``www.``): each label suffix is listed both bare and prefixed.
    """
    suffixes = label_suffixes(host)
    return [*suffixes, *(_SEED_PREFIX + suffix for suffix in suffixes)]


def best_entity_match(host: str | None, by_host: Mapping[str, int]) -> int | None:
    """The entity of the longest stored domain ``host`` belongs to.

    Longest wins so a specific institution domain outranks a broader parent.
    A tie between different entities is not guessed: two spellings of the same
    domain may point at one entity (then it is an answer), but two different
    entities make the host ambiguous and ``None`` is returned.
    """
    value = normalise_host(host)
    if not value:
        return None
    best_length = -1
    best: set[int] = set()
    for domain, entity_id in by_host.items():
        candidate = normalise_host(domain)
        if not host_matches(value, candidate):
            continue
        if len(candidate) > best_length:
            best_length = len(candidate)
            best = {int(entity_id)}
        elif len(candidate) == best_length:
            best.add(int(entity_id))
    return next(iter(best)) if len(best) == 1 else None


__all__ = [
    "best_entity_match",
    "document_host",
    "host_matches",
    "label_suffixes",
    "normalise_host",
    "seed_variants",
]
