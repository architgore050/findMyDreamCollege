"""Resolve the SearXNG endpoint for a gap-fill run.

The registry value is the docker-compose hostname (``http://searxng:8080``),
which does not resolve on the host. Resolution order, first hit wins:

1. ``SEARXNG_URL`` - an operator export always wins;
2. the registry ``base_url`` when its host resolves;
3. the compose-published localhost port
   (``http://127.0.0.1:${SEARXNG_PORT:-8888}``).

The chosen URL and where it came from are recorded in the run summary, so a
run never silently talks to a different endpoint than the one reported.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

DEFAULT_COMPOSE_PORT = "8888"

Source = str  # environment | registry | compose


@dataclass(frozen=True)
class SearchEndpoint:
    """One resolved search base URL plus the provenance of the choice."""

    base_url: str
    source: Source

    def as_dict(self) -> dict[str, str]:
        return {"base_url": self.base_url, "source": self.source}


def host_resolves(host: str) -> bool:
    """True when ``host`` resolves on this machine (DNS only, no connection)."""
    if not host:
        return False
    try:
        socket.getaddrinfo(host, None)
    except OSError:
        return False
    return True


def resolve_searxng_base_url(
    configured: str | None,
    *,
    environ: Mapping[str, str] | None = None,
    resolves: Callable[[str], bool] | None = None,
) -> SearchEndpoint | None:
    """First usable SearXNG URL, or ``None`` when no candidate resolves."""
    env = os.environ if environ is None else environ
    resolve = resolves or host_resolves
    exported = str(env.get("SEARXNG_URL", "") or "").strip()
    if exported:
        return SearchEndpoint(exported, "environment")
    configured = str(configured or "").strip()
    if configured and resolve(_host(configured)):
        return SearchEndpoint(configured, "registry")
    port = str(env.get("SEARXNG_PORT", "") or "").strip() or DEFAULT_COMPOSE_PORT
    compose = f"http://127.0.0.1:{port}"
    if resolve(_host(compose)):
        return SearchEndpoint(compose, "compose")
    return None


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").strip()


__all__ = [
    "DEFAULT_COMPOSE_PORT",
    "SearchEndpoint",
    "host_resolves",
    "resolve_searxng_base_url",
]
