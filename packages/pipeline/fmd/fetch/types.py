"""Shared fetch-layer value types (brief §7).

Nothing here performs I/O. The types are deliberately plain so tests can build
responses without a network stack and so every tier returns the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import format_datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fmd.net.policy import Timeouts

# Statuses that indicate an anti-bot block. These are the *only* signals that
# may escalate to a stealth tier (brief §7). 429 is deliberately absent: a
# rate limit is answered with politeness backoff / Retry-After, never with a
# stealth-tier escalation (CR-55).
BLOCK_STATUSES: frozenset[int] = frozenset({403, 503})
TERMINAL_STATUSES: frozenset[int] = frozenset({404, 410})


def http_date(value: datetime | str | None) -> str | None:
    """Render a stored ``documents.last_modified`` as an HTTP-date header value.

    ``documents.last_modified`` is a ``timestamptz``; ``If-Modified-Since`` needs
    an IMF-fixdate string in GMT. Passing a string through unchanged keeps this
    usable for a value read straight off a response header.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return format_datetime(value.astimezone(UTC), usegmt=True)


class TierUnavailable(RuntimeError):
    """A stealth tier is not installed.

    The base install must keep working without the ``crawl`` extra, so tier
    imports happen lazily and this error names the extra to install.
    """


class FetchError(RuntimeError):
    """Transport-level failure returned by a tier."""


class ResponseTooLarge(RuntimeError):
    """A streaming body crossed the registry physical size bound (CR-54).

    Carries the measured bytes received and the cap so the coded failure
    report (``response_too_large``) is exact; the partial body is discarded,
    never stored as a truncated page.
    """

    def __init__(self, bytes_received: int, cap: int) -> None:
        self.bytes_received = int(bytes_received)
        self.cap = int(cap)
        super().__init__(
            f"response_too_large: received {self.bytes_received} bytes (cap {self.cap})"
        )


class UnsupportedReplay(RuntimeError):
    """A tier cannot faithfully replay this request's method/body.

    A tier must raise this instead of silently downgrading (for example, a
    browser tier asked to replay a POST would otherwise send a GET and return a
    plausible-looking page). The ladder records the refusal as its own outcome;
    it is never treated as a successful fetch.
    """


@dataclass(frozen=True)
class RobotsDecision:
    """The logged answer to "may this crawler fetch this URL?".

    ``checked_at`` is when the underlying robots.txt was fetched (the
    decision time), carried so persisted rows stamp the decision's age,
    not the later apply time. ``None`` on hand-built decisions (tests,
    injected fakes) means the apply-time stamp is used instead.
    """

    url: str
    allowed: bool
    reason: str
    crawl_delay: float | None = None
    sitemaps: tuple[str, ...] = ()
    status: int | None = None
    checked_at: datetime | None = None


@dataclass(frozen=True)
class FetchRequest:
    """One request, usually a conditional GET.

    ``method``/``body``/``headers`` are the replay shape persisted by the
    frontier (migration 0001). Defaults preserve the conditional-GET behaviour
    older call sites rely on. ``body`` accepts ``bytes``/``str`` verbatim, or a
    mapping which is sent form-urlencoded; use ``json_body`` for JSON.
    """

    url: str
    etag: str | None = None
    last_modified: str | None = None
    referer: str | None = None
    method: str = "GET"
    body: bytes | str | dict[str, Any] | None = None
    headers: dict[str, str] = field(default_factory=dict)
    json_body: Any | None = None
    #: Per-request timeout override (robots.txt / per-host tiers). ``None``
    #: keeps the client's pooled defaults.
    timeouts: Timeouts | None = None

    @classmethod
    def revalidate(
        cls,
        url: str,
        *,
        etag: str | None = None,
        last_modified: datetime | str | None = None,
        referer: str | None = None,
        method: str = "GET",
        body: bytes | str | dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        json_body: Any | None = None,
    ) -> FetchRequest:
        """Build a conditional request from stored validators (``documents`` row).

        A 304 answer means the caller must not write a snapshot but must still
        bump ``documents.last_seen``. A POST keeps its body and headers: the
        conditional headers are added, never substituted for the replay shape.
        """
        return cls(
            url=url,
            etag=etag,
            last_modified=http_date(last_modified),
            referer=referer,
            method=method,
            body=body,
            headers=dict(headers or {}),
            json_body=json_body,
        )


@dataclass
class FetchResult:
    """One fetch attempt, including the tier that produced it.

    ``status == 0`` means no HTTP response was received (transport failure,
    robots refusal, or quarantine). ``final_url`` is followed redirects.
    """

    url: str
    final_url: str
    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    fetcher_tier: str = "none"
    #: Effective HTTP method actually sent (never inferred from the URL).
    method: str = "GET"
    elapsed_ms: float = 0.0
    robots: RobotsDecision | None = None
    error: str | None = None
    quarantined: bool = False

    @property
    def not_modified(self) -> bool:
        return self.status == 304

    @property
    def costs_budget(self) -> bool:
        """A 304 is a revalidation, not a fresh page; it costs no crawl budget."""
        return self.status != 304 and self.status != 0

    @property
    def blocked(self) -> bool:
        return self.status in BLOCK_STATUSES or "cf-mitigated" in self.headers

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def text(self) -> str:
        encoding = "utf-8"
        content_type = self.headers.get("content-type", "")
        marker = "charset="
        if marker in content_type.lower():
            encoding = content_type.lower().split(marker, 1)[1].split(";", 1)[0].strip()
        return self.body.decode(encoding, errors="replace")


@runtime_checkable
class TierFetcher(Protocol):
    """A single rung of the ladder."""

    name: str

    def fetch(self, request: FetchRequest) -> FetchResult:  # pragma: no cover - protocol
        ...


class Clock(Protocol):
    """Injectable time source; tests use a deterministic fake."""

    def now(self):  # pragma: no cover - protocol
        ...

    def monotonic(self) -> float:  # pragma: no cover - protocol
        ...
