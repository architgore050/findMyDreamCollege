"""One HTTP policy for every outbound call (brief §7, runbook §7).

The hostel-wifi failure modes this module exists for:

* a DNS lookup that hangs for 8 s on three hosts instead of failing at once;
* a read that never ends because the server drip-feeds a body;
* retries that hammer a host that already said ``429`` with ``Retry-After``;
* a total outage that turns one run into hundreds of per-item timeouts.

The policy is deliberately boring:

======================  =====================================================
connect timeout         4 s (covers DNS + TCP + TLS)
read/write timeout      20 s default, scales with ``max_tokens`` for LLMs
pool timeout            4 s
retries                 bounded transport retries (registry ``max_attempts``),
                        including DNS; HTTP 4xx, robots blocks and TLS/cert
                        errors are never retried
backoff                 full-jitter exponential, base → max (registry)
``Retry-After``         numeric seconds *and* HTTP-date, capped at 300 s
outage breaker          3 consecutive transport failures across ≥2 distinct
                        domains → connectivity probe first: a healthy probe
                        means per-host failures (keep crawling); else outage
                        state: back off, probe, recover on any success, abort
                        only after ``outage_budget_s``
                        (one slow host is per-host backoff, not an outage)
======================  =====================================================

Every class here is injectable (clock, sleeper, RNG), so tests assert bounded
attempts without sleeping and without touching the network.
"""

from __future__ import annotations

import errno
import logging
import math
import random
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

#: Reason string every stage reports when the network itself is gone. It is a
#: distinct value on purpose: "no network" is not a per-document failure and
#: must not be recorded as one.
NETWORK_UNAVAILABLE = "network_unavailable"

#: Statuses worth a retry. 4xx other than 408/425/429 never is: auth, robots and
#: not-found answers do not improve by asking again.
RETRYABLE_STATUSES: frozenset[int] = frozenset({408, 425, 429, 500, 502, 503, 504})

#: Faults that indicate the *network* is down (not one host misbehaving). Three
#: in a row across distinct hosts enter the outage state so a stage backs off
#: and probes instead of failing every remaining item for minutes.
OUTAGE_KINDS: frozenset[str] = frozenset(
    {"dns_failure", "connect_timeout", "connection_error", "network_unreachable"}
)

#: Transport faults whose retry belongs on a *later* run, not inside a long one.
TIMEOUT_FAULT_KINDS: frozenset[str] = frozenset(
    {
        "connect_timeout",
        "read_timeout",
        "write_timeout",
        "pool_timeout",
        "request_timeout",
        "transfer_timeout",
    }
)

#: Fault kinds a later attempt can plausibly fix: the retryable transport faults
#: :func:`classify_exception` produces plus the retryable HTTP answers
#: (:func:`classify_status`: 408/425/429/5xx). TLS/certificate errors, 4xx policy
#: answers and proxy misconfiguration are deliberately absent: retrying does not
#: fix them, so a crawl records them as failures instead of deferrals.
RETRYABLE_FAULT_KINDS: frozenset[str] = frozenset(
    {
        "dns_failure",
        "connection_error",
        "network_unreachable",
        "connect_timeout",
        "read_timeout",
        "write_timeout",
        "pool_timeout",
        "request_timeout",
        "connection_reset",
        "truncated_body",
        "transfer_timeout",
        "rate_limited",
        "server_error",
    }
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Timeouts:
    """Connect/read/write/pool timeouts in seconds."""

    connect: float = 4.0
    read: float = 20.0
    write: float = 20.0
    pool: float = 4.0
    #: Optional wall-clock ceiling for the whole exchange. ``None`` lets the
    #: per-phase timeouts govern, which is what streaming downloads want.
    total: float | None = None

    def as_httpx(self) -> httpx.Timeout:
        if self.total is not None:
            return httpx.Timeout(
                self.total,
                connect=self.connect,
                read=self.read,
                write=self.write,
                pool=self.pool,
            )
        return httpx.Timeout(connect=self.connect, read=self.read, write=self.write, pool=self.pool)


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retries with full jitter (``random.uniform(0, delay)``)."""

    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 30.0
    #: A server ``Retry-After`` is honoured but capped: a hostile or wrong value
    #: must not stall a run for an hour.
    max_retry_after: float = 300.0


DEFAULT_TIMEOUTS = Timeouts()
DEFAULT_RETRY = RetryPolicy()


# ---------------------------------------------------------------------------
# Registry-driven fetch policy (config/acquire.yaml `web_politeness.fetch`)
# ---------------------------------------------------------------------------


#: WHATWG special schemes: for these, a backslash is a path separator and
#: canonicalising it to ``/`` is what a browser (and the server) does with a
#: site-published ``assets\\IQAC\\file.pdf`` href. Query and fragment keep
#: their backslashes in every scheme: there ``\\`` is data, not a separator.
SPECIAL_SCHEMES: frozenset[str] = frozenset({"http", "https", "ws", "wss", "ftp", "file"})

_SCHEME_SEPARATOR_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):[\\/]+")


def canonical_url(url: str, *, prefer_https: bool = True) -> str:
    """Lowercase host, drop userinfo/trailing dot, optionally upgrade http→https.

    Used for robots.txt origins, for seed normalisation and at frontier
    enqueue. It never changes a port and never contacts the network.
    ``prefer_https`` follows the registry's ``canonicalise_https`` switch; a
    non-HTTP scheme is left alone. For WHATWG special schemes (http/https/
    ws/wss/ftp/file) a backslash is a path separator — in the scheme
    separator, terminating the authority, and through the path — and is
    canonicalised to ``/``; query and fragment backslashes are data and
    survive untouched, as do backslashes under any non-special scheme.
    """
    raw = (url or "").strip()
    if not raw:
        return raw
    scheme_match = _SCHEME_SEPARATOR_RE.match(raw)
    if scheme_match and scheme_match.group(1).lower() in SPECIAL_SCHEMES:
        raw = f"{scheme_match.group(1).lower()}://{raw[scheme_match.end() :]}"
    elif raw[:2] in ("\\\\", "\\/"):
        # Scheme-relative with backslash separators: // in WHATWG dress.
        raw = "//" + raw[2:]
    parts = urlsplit(raw)
    scheme = (parts.scheme or "https").lower()
    path = parts.path
    netloc = parts.netloc
    if scheme in SPECIAL_SCHEMES:
        if "\\" in netloc:
            # Backslash terminates the authority for special schemes:
            # https://host\assets\x -> host + /assets/x.
            netloc, _, authority_tail = netloc.partition("\\")
            path = "/" + authority_tail + path
            parts = parts._replace(netloc=netloc, path=path)
        path = parts.path.replace("\\", "/")
    try:
        port = parts.port
    except ValueError:
        return raw
    if prefer_https and scheme == "http":
        scheme = "https"
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        return raw
    netloc = f"{host}:{port}" if port is not None else host
    return urlunsplit((scheme, netloc, path, parts.query, parts.fragment))


def ca_context(path: str | None) -> ssl.SSLContext | bool:
    """Add an operator-supplied CA bundle *on top of* the system trust roots.

    Verification stays on: this is the "trust the missing intermediate" path,
    never ``verify=False``. An unreadable bundle degrades to the system roots
    with a warning instead of disabling TLS verification.
    """
    if not path:
        return True
    context = ssl.create_default_context()
    try:
        context.load_verify_locations(cafile=path)
    except (OSError, ssl.SSLError) as exc:
        logger.warning("CA bundle %s could not be loaded: %s", path, exc)
        return True
    return context


def resolve_bundle_path(path: str) -> str:
    """Resolve a registry CA-bundle path: relative paths live under ``config/``.

    The registry is the only place the bundle is named (invariant 7), so a
    relative value is anchored to the config directory rather than to the
    process cwd (tests, CLI and the worker run from different directories).
    An unresolvable config directory is an error, never a raw relative path.
    """
    from fmd.paths import resolve_config_dir

    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    return str(resolve_config_dir() / candidate)


def host_bundle(bundles: Mapping[str, str], url: str) -> str | None:
    """The CA bundle declared for ``url``'s host, longest suffix wins.

    ``naac.gov.in`` matches ``naac.gov.in`` before ``gov.in``; a bare suffix
    entry (no leading dot) also matches its subdomains, which is what a
    registry key like ``gov.in`` means.
    """
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    if not host:
        return None
    best: tuple[int, str] | None = None
    for suffix, path in bundles.items():
        key = str(suffix).lower().lstrip(".").rstrip(".")
        if not key or not path:
            continue
        if (host == key or host.endswith("." + key)) and (best is None or len(key) > best[0]):
            best = (len(key), str(path))
    return best[1] if best else None


#: Margin added to the maximum transfer deadline to derive the frontier
#: claim lease: a claim can legitimately span one whole max-length transfer
#: (``transfer_max_s``), so the lease must exceed it or a live claim on a
#: slow drip is requeued under its owner. Lease = transfer_max_s + 300 s
#: (config/acquire.yaml carries the same arithmetic: 1756 + 300 = 2056).
FRONTIER_LEASE_MARGIN_S: float = 300.0


@dataclass(frozen=True)
class FetchPolicy:
    """All network numbers the fetch path uses, from the registry.

    Defaults mirror the historical in-code constants so a deployment that does
    not declare the block behaves exactly as before. Nothing here raises
    concurrency or relaxes robots/TLS.
    """

    timeouts: Timeouts = DEFAULT_TIMEOUTS
    robots_timeouts: Timeouts = Timeouts(connect=3.0, read=8.0, write=5.0, pool=3.0)
    curl_timeout: float = 25.0
    host_timeouts: Mapping[str, Timeouts] = field(default_factory=dict)
    retry: RetryPolicy = field(default_factory=lambda: replace(DEFAULT_RETRY, max_attempts=2))
    robots_retry: RetryPolicy | None = None
    ca_bundle: str = ""
    #: Per-host extra CA bundles (host suffix -> path), additive to system
    #: roots like ``ca_bundle``. A host whose server sends an incomplete
    #: chain (naac.gov.in) is trusted by its missing intermediate only.
    ca_bundles: Mapping[str, str] = field(default_factory=dict)
    robots_escalate_transport: bool = True
    canonicalise_https: bool = True
    timeout_requeue_s: float = 1800.0
    #: Consecutive `transfer_timeout` aborts on one registrable domain within
    #: one drain before its remaining queued refs are parked for
    #: ``timeout_requeue_s`` with reason ``domain_slow_transfer_cooldown``
    #: (``web_politeness.fetch.slow_transfer_domain_aborts``). Derived from the
    #: 14 observed projection aborts / 600 medium-crawl attempts, all on one
    #: host. Decision record in config/acquire.yaml.
    slow_transfer_domain_aborts: int = 3
    #: Total-transfer deadline for the streaming httpx tier
    #: (``web_politeness.fetch.transfer``): deadline_s =
    #: ``min(max_s, base_s + content_length / min_bytes_per_s)``; an unknown
    #: content-length gets ``max_s``. Derivations in config/acquire.yaml.
    transfer_base_s: float = 48.0
    transfer_min_bytes_per_s: float = 17000.0
    transfer_max_s: float = 1756.0
    #: Minimum transfer-phase sample before a rate projection may abort a
    #: transfer early (``web_politeness.fetch.transfer.projection_*``). Below
    #: either floor the observed rate is dominated by connect/TLS/first-byte
    #: latency and single-window burstiness, not the sustained drip rate, so
    #: projecting from it would abort transfers that would have finished
    #: inside their deadline. 5 s / 64 KiB: at the slowest legitimate rate
    #: (17 KB/s) 5 s already carries ~85 KiB, so a legitimate drip reaches
    #: both floors within seconds while a hopeless one is still caught long
    #: before its deadline. Derivation in config/acquire.yaml.
    transfer_projection_min_elapsed_s: float = 5.0
    transfer_projection_min_bytes: int = 65536
    not_found_recheck_s: float = 90 * 86400.0
    #: A row that exhausted its attempts is parked, not buried: after this
    #: cooldown it becomes due again (a transient 5xx or a host that recovered).
    failed_recheck_s: float = 7 * 86400.0
    max_frontier_backoff_s: float = 1800.0
    #: Cap on parked frontier rows (failed or 404-expired) revived per crawl
    #: run. Retries are real work, but an unbounded revival would fill the run
    #: with old failures and starve new discoveries; the rest stay parked.
    revive_max_per_run: int = 25
    #: Share of seen refs that were already terminal (done/failed) at or above
    #: which a crawl run is recorded as ``saturated``. A high value means the
    #: run mostly replayed the frontier: a warning, never a failure.
    saturation_threshold: float = 0.9
    #: Crawl fetch width across DISTINCT registrable domains
    #: (``web_politeness.crawl.max_in_flight``). Politeness is per domain, so
    #: the effective width is ``min(this, distinct domains due)``; the cap only
    #: bounds worker threads and pooled connections.
    crawl_max_in_flight: int = 8
    #: Ordered-application submit window as a multiple of
    #: ``crawl_max_in_flight`` (``web_politeness.crawl.submit_window_multiple``).
    #: Bodies are disk-backed by workers, so a retained attempt is metadata
    #: only; submission-order application is unchanged. Decision record in
    #: config/acquire.yaml.
    crawl_submit_window_multiple: int = 4
    #: Frontier admission bound (``web_politeness.crawl.admission_max_queued``):
    #: max queued frontier rows discovery may create before neutral/low refs
    #: are deferred in their enumeration cursors (high-priority refs still
    #: admitted). Decision record in config/acquire.yaml. 0 = unbounded.
    admission_max_queued: int = 1000
    #: Per-registrable-domain share of the admission bound
    #: (``web_politeness.crawl.admission_per_domain_cap``), derived from
    #: ceil(admission_max_queued / crawl_max_in_flight) at the registry values
    #: (1000/8 = 125). Reserves W distinct-domain slots inside the total bound
    #: so one domain cannot starve W_eff. Decision record in config/acquire.yaml.
    admission_per_domain_cap: int = 125
    #: Depth-first single-domain exhaustion
    #: (``web_politeness.crawl.domain_exhaustion``): attempt all due refs of one
    #: registrable domain before opening the next distinct domain. Politeness
    #: (1 rps/domain, 1 in-flight/domain, robots/Crawl-delay) is unchanged.
    domain_exhaustion: bool = True
    #: Total distinct domains exhausted per crawl run
    #: (``web_politeness.crawl.max_domains_per_run``; small=3, medium=10,
    #: large=30, derived from ~33 corpus documents/domain). Once reached, the
    #: drain stops admitting new domains and reports the remaining census.
    max_domains_per_run: int = 10
    #: Outage breaker. A *global* "the network is down" state must require
    #: failures across at least ``outage_min_hosts`` distinct registrable
    #: domains within ``outage_window_s`` seconds, not one slow/unreachable
    #: host. A single host's connect_timeouts are handled by per-host
    #: backoff/quarantine (fmd.fetch.politeness), never by aborting the stage.
    #: ``outage_min_hosts=1`` restores the historical single-host behaviour
    #: (used by the LLM router, where one dead endpoint *is* the outage).
    outage_threshold: int = 3
    outage_min_hosts: int = 2
    outage_window_s: float = 120.0
    #: How long the crawl keeps backing off and probing after a global outage
    #: before it aborts honestly. The link may come back at any time: the next
    #: successful fetch closes the outage and resets the budget.
    outage_budget_s: float = 600.0
    #: Probe spacing (exponential from interval to max, jittered). Probes are
    #: real fetches, so politeness and per-domain limits still apply.
    outage_probe_interval_s: float = 30.0
    outage_probe_max_interval_s: float = 300.0
    #: Known-good endpoints asked before the breaker declares the network down.
    #: Individual crawled hosts die or block while the link is fine; without a
    #: probe the breaker can only guess. Empty restores the historical
    #: abort-on-trip behaviour (documented in config/acquire.yaml).
    outage_probe_urls: tuple[str, ...] = ()
    #: Wall-clock ceiling for the whole probe (all URLs share the budget).
    outage_probe_timeout_s: float = 5.0
    #: Per-registrable-domain request rate when no robots crawl-delay or
    #: per-domain override applies (``web_politeness.default_rps``). This is
    #: the single reader of that registry value: the ladder constructs its
    #: politeness manager with it instead of a hardcoded copy.
    default_rps: float = 1.0
    #: Physical response-size bound enforced *during* streaming
    #: (``web_politeness.fetch.max_page_bytes``; derivation in
    #: config/acquire.yaml). A body that crosses it aborts the transfer with
    #: a coded ``response_too_large`` failure — never a silent truncation.
    max_page_bytes: int = 134_217_728
    #: How long a frontier ``in_progress`` claim may sit untouched before a
    #: later drain may requeue it (``web_politeness.fetch.frontier_lease_s``).
    #: A fresh claim is live work; only an expired lease is crash residue.
    #: Default derives from the transfer deadline: 1756 + 300 = 2056 s, so a
    #: claim spanning one max-length transfer is never stolen as stale.
    frontier_lease_s: float = 2056.0
    #: Recheck cooldown stamped on a blocked (quarantined) frontier row
    #: (``web_politeness.fetch.blocked_recheck_s``): after it elapses the row
    #: revives to ``queued`` like a parked failed row.
    blocked_recheck_s: float = 21_600.0

    def __post_init__(self) -> None:
        if self.frontier_lease_s <= self.transfer_max_s:
            raise ValueError(
                "frontier_lease_s must exceed transfer_max_s "
                f"(lease {self.frontier_lease_s!r}s <= max transfer "
                f"{self.transfer_max_s!r}s): a claim spanning one max-length "
                "transfer would be requeued under its live owner"
            )
        object.__setattr__(self, "host_timeouts", dict(self.host_timeouts or {}))
        object.__setattr__(self, "ca_bundles", dict(self.ca_bundles or {}))
        if self.robots_retry is None:
            object.__setattr__(self, "robots_retry", self.retry)

    def for_host(self, url: str) -> Timeouts:
        """Host-specific timeouts, else the tier default (exact host first)."""
        host = (urlsplit(url).hostname or "").lower().rstrip(".")
        if host in self.host_timeouts:
            return self.host_timeouts[host]
        for suffix, value in self.host_timeouts.items():
            if host.endswith("." + suffix):
                return value
        return self.timeouts

    def transfer_deadline_s(self, content_length: int | None) -> float:
        """Wall-clock budget for one whole streaming transfer (seconds).

        Scaled with the declared size at the slowest legitimate observed
        rate, never below ``base_s`` and never above ``max_s``; an absent or
        unparsable length is granted the clamp itself (the budget a drip
        that hides its size can burn, and no more).
        """
        if content_length is None or int(content_length) < 0:
            return self.transfer_max_s
        scaled = self.transfer_base_s + int(content_length) / self.transfer_min_bytes_per_s
        return min(self.transfer_max_s, scaled)

    def transfer_projection_exceeded_s(
        self,
        *,
        bytes_received: int,
        transfer_elapsed_s: float,
        total_elapsed_s: float,
        content_length: int | None,
    ) -> float | None:
        """Projected total transfer time when it proves the deadline hopeless.

        The rate is measured over the transfer phase only (response headers
        received -> now), so a slow connect does not poison the estimate for
        a transfer that then drips at a legitimate rate. The projection is
        ``total_elapsed_s + remaining / rate`` against the same deadline the
        hard expiry uses; a transfer whose projection stays within the
        deadline never aborts here (finishers are preserved). Returns
        ``None`` - no early abort - when the sample is below the registry
        floors, when nothing remains, or when the length is unknown: without
        a declared size there is no remaining-bytes estimate, so an
        unknown-length transfer is bounded only by the hard ``max_s``
        deadline, never by a rate guess.
        """
        if content_length is None or int(content_length) < 0:
            return None
        remaining = int(content_length) - int(bytes_received)
        if remaining <= 0 or transfer_elapsed_s <= 0 or bytes_received <= 0:
            return None
        if (
            transfer_elapsed_s < self.transfer_projection_min_elapsed_s
            or bytes_received < self.transfer_projection_min_bytes
        ):
            return None
        rate = bytes_received / transfer_elapsed_s
        projected_s = total_elapsed_s + remaining / rate
        if projected_s > self.transfer_deadline_s(content_length):
            return projected_s
        return None

    @property
    def verify(self) -> ssl.SSLContext | bool:
        return ca_context(self.ca_bundle)

    def bundle_for(self, url: str) -> str | None:
        """The resolved CA bundle declared for this URL's host, if any."""
        path = host_bundle(self.ca_bundles, url)
        return resolve_bundle_path(path) if path else None

    def verify_for(self, url: str) -> ssl.SSLContext | bool:
        """TLS verification for one URL: host bundle first, then the global one.

        Verification is never disabled; an unknown host falls back to the
        global ``ca_bundle`` (possibly system roots only).
        """
        return ca_context(self.bundle_for(url) or self.ca_bundle)


def _positive(value: Any, default: float, *, key: str = "value") -> float:
    """A registry number that must be positive when declared.

    Absent (``None``) keeps the documented default; a declared but
    unparsable, boolean or non-positive value is a registry error and
    raises naming the key — never a silent code default (CR-50).
    """
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"invalid fetch policy {key}={value!r}: must be a positive number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid fetch policy {key}={value!r}: must be a positive number"
        ) from exc
    if parsed <= 0:
        raise ValueError(f"invalid fetch policy {key}={value!r}: must be a positive number")
    return parsed


def _non_negative(value: Any, default: float, *, key: str = "value") -> float:
    """Like :func:`_positive`, but 0 is meaningful (immediate outage abort)."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"invalid fetch policy {key}={value!r}: must be a non-negative number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid fetch policy {key}={value!r}: must be a non-negative number"
        ) from exc
    if parsed < 0:
        raise ValueError(f"invalid fetch policy {key}={value!r}: must be a non-negative number")
    return parsed


def _declared_int(value: Any, default: int, *, key: str, minimum: int) -> int:
    """A declared integer registry value; invalid declarations raise (CR-50)."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"invalid fetch policy {key}={value!r}: must be an integer >= {minimum}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid fetch policy {key}={value!r}: must be an integer >= {minimum}"
        ) from exc
    if str(value).strip() not in (str(parsed), f"+{parsed}") and not isinstance(value, int):
        # Reject "2.5"-style declarations int() would truncate silently.
        raise ValueError(f"invalid fetch policy {key}={value!r}: must be an integer >= {minimum}")
    if parsed < minimum:
        raise ValueError(f"invalid fetch policy {key}={value!r}: must be an integer >= {minimum}")
    return parsed


def _declared_bool(value: Any, default: bool, *, key: str) -> bool:
    """A declared boolean registry value; invalid declarations raise (CR-50)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"invalid fetch policy {key}={value!r}: must be a boolean")


def _timeouts(value: Any, base: Timeouts, *, key: str = "timeouts") -> Timeouts:
    if value is None:
        return base
    if not isinstance(value, Mapping):
        raise ValueError(f"invalid fetch policy {key}={value!r}: must be a mapping")
    return replace(
        base,
        connect=_positive(value.get("connect"), base.connect, key=f"{key}.connect"),
        read=_positive(value.get("read"), base.read, key=f"{key}.read"),
        write=_positive(value.get("write"), base.write, key=f"{key}.write"),
        pool=_positive(value.get("pool"), base.pool, key=f"{key}.pool"),
    )


def _policy_retry(value: Any, *, key: str = "retry") -> RetryPolicy:
    if value is None:
        return replace(DEFAULT_RETRY, max_attempts=2)
    if not isinstance(value, Mapping):
        raise ValueError(f"invalid fetch policy {key}={value!r}: must be a mapping")
    attempts = _declared_int(value.get("max_attempts"), 2, key=f"{key}.max_attempts", minimum=1)
    return RetryPolicy(
        max_attempts=attempts,
        base_delay=_positive(value.get("base_delay_s"), 0.5, key=f"{key}.base_delay_s"),
        max_delay=_positive(value.get("max_delay_s"), 30.0, key=f"{key}.max_delay_s"),
        max_retry_after=_positive(
            value.get("max_retry_after_s"), 300.0, key=f"{key}.max_retry_after_s"
        ),
    )


def fetch_policy_from_mapping(value: Any) -> FetchPolicy:
    """Parse ``web_politeness.fetch`` from a plain mapping (offline-testable)."""
    if value is not None and not isinstance(value, Mapping):
        raise ValueError(f"invalid fetch policy web_politeness.fetch={value!r}: must be a mapping")
    raw: Mapping[str, Any] = value if isinstance(value, Mapping) else {}
    tiers_raw = raw.get("tiers")
    if tiers_raw is not None and not isinstance(tiers_raw, Mapping):
        raise ValueError(f"invalid fetch policy tiers={tiers_raw!r}: must be a mapping")
    tiers = tiers_raw or {}
    default = _timeouts(tiers.get("httpx"), DEFAULT_TIMEOUTS)
    robots = _timeouts(raw.get("robots"), Timeouts(connect=3.0, read=8.0, write=5.0, pool=3.0))
    hosts_raw = raw.get("hosts") if isinstance(raw.get("hosts"), Mapping) else {}
    hosts = {
        str(host).lower().lstrip("."): _timeouts(spec, default) for host, spec in hosts_raw.items()
    }
    bundles_raw = raw.get("ca_bundles") if isinstance(raw.get("ca_bundles"), Mapping) else {}
    ca_bundles = {
        str(host).lower().lstrip("."): str(path) for host, path in bundles_raw.items() if path
    }
    curl = tiers.get("curl_cffi")
    curl_read = curl.get("read") if isinstance(curl, Mapping) else raw.get("curl_timeout_s")
    outage_raw = raw.get("outage")
    if outage_raw is not None and not isinstance(outage_raw, Mapping):
        raise ValueError(f"invalid fetch policy outage={outage_raw!r}: must be a mapping")
    outage = outage_raw or {}
    outage_threshold = _declared_int(outage.get("threshold"), 3, key="outage.threshold", minimum=1)
    outage_min_hosts = _declared_int(outage.get("min_hosts"), 2, key="outage.min_hosts", minimum=1)
    probe_urls = outage.get("probe_urls") or ()
    if isinstance(probe_urls, str):
        probe_urls = (probe_urls,)
    revive_max = _declared_int(
        raw.get("revive_max_per_run"), 25, key="revive_max_per_run", minimum=0
    )
    saturation = _positive(raw.get("saturation_threshold"), 0.9, key="saturation_threshold")
    if saturation > 1.0:
        raise ValueError(f"invalid fetch policy saturation_threshold={saturation!r}: must be <= 1")
    crawl_raw = raw.get("crawl")
    if crawl_raw is not None and not isinstance(crawl_raw, Mapping):
        raise ValueError(f"invalid fetch policy crawl={crawl_raw!r}: must be a mapping")
    crawl = crawl_raw or {}
    crawl_max_in_flight = _declared_int(
        crawl.get("max_in_flight"), 8, key="crawl.max_in_flight", minimum=1
    )
    crawl_submit_window_multiple = _declared_int(
        crawl.get("submit_window_multiple"), 4, key="crawl.submit_window_multiple", minimum=1
    )
    admission_max_queued = _declared_int(
        crawl.get("admission_max_queued"), 1000, key="crawl.admission_max_queued", minimum=0
    )
    admission_per_domain_cap = _declared_int(
        crawl.get("admission_per_domain_cap"),
        math.ceil(admission_max_queued / crawl_max_in_flight) if admission_max_queued else 0,
        key="crawl.admission_per_domain_cap",
        minimum=1,
    )
    domain_exhaustion = _declared_bool(
        crawl.get("domain_exhaustion"), True, key="crawl.domain_exhaustion"
    )
    max_domains_per_run = _declared_int(
        crawl.get("max_domains_per_run"), 10, key="crawl.max_domains_per_run", minimum=1
    )
    transfer_raw = raw.get("transfer")
    if transfer_raw is not None and not isinstance(transfer_raw, Mapping):
        raise ValueError(f"invalid fetch policy transfer={transfer_raw!r}: must be a mapping")
    transfer = transfer_raw or {}
    transfer_base_s = _positive(transfer.get("base_s"), 48.0, key="transfer.base_s")
    transfer_max_s = max(
        transfer_base_s, _positive(transfer.get("max_s"), 1756.0, key="transfer.max_s")
    )
    return FetchPolicy(
        timeouts=default,
        robots_timeouts=robots,
        curl_timeout=_positive(curl_read, 25.0, key="tiers.curl_cffi.read"),
        host_timeouts=hosts,
        retry=_policy_retry(raw.get("retry"), key="retry"),
        robots_retry=_policy_retry(raw.get("robots_retry") or raw.get("retry"), key="robots_retry"),
        ca_bundle=str(raw.get("ca_bundle") or ""),
        ca_bundles=ca_bundles,
        robots_escalate_transport=bool(raw.get("robots_escalate_transport", True)),
        canonicalise_https=bool(raw.get("canonicalise_https", True)),
        timeout_requeue_s=_positive(raw.get("timeout_requeue_s"), 1800.0, key="timeout_requeue_s"),
        slow_transfer_domain_aborts=_declared_int(
            raw.get("slow_transfer_domain_aborts"), 3, key="slow_transfer_domain_aborts", minimum=1
        ),
        transfer_base_s=transfer_base_s,
        transfer_min_bytes_per_s=_positive(
            transfer.get("min_bytes_per_s"), 17000.0, key="transfer.min_bytes_per_s"
        ),
        transfer_max_s=transfer_max_s,
        transfer_projection_min_elapsed_s=_positive(
            transfer.get("projection_min_elapsed_s"), 5.0, key="transfer.projection_min_elapsed_s"
        ),
        transfer_projection_min_bytes=int(
            _positive(
                transfer.get("projection_min_bytes"), 65536.0, key="transfer.projection_min_bytes"
            )
        ),
        not_found_recheck_s=_positive(
            raw.get("not_found_recheck_days"), 90, key="not_found_recheck_days"
        )
        * 86400.0,
        failed_recheck_s=_positive(raw.get("failed_recheck_days"), 7, key="failed_recheck_days")
        * 86400.0,
        max_frontier_backoff_s=_positive(
            raw.get("max_frontier_backoff_s"), 1800.0, key="max_frontier_backoff_s"
        ),
        revive_max_per_run=revive_max,
        saturation_threshold=saturation,
        crawl_max_in_flight=crawl_max_in_flight,
        crawl_submit_window_multiple=crawl_submit_window_multiple,
        admission_max_queued=admission_max_queued,
        admission_per_domain_cap=admission_per_domain_cap,
        domain_exhaustion=domain_exhaustion,
        max_domains_per_run=max_domains_per_run,
        outage_threshold=outage_threshold,
        outage_min_hosts=outage_min_hosts,
        outage_window_s=_positive(outage.get("window_s"), 120.0, key="outage.window_s"),
        outage_budget_s=_non_negative(outage.get("budget_s"), 600.0, key="outage.budget_s"),
        outage_probe_interval_s=_positive(
            outage.get("probe_interval_s"), 30.0, key="outage.probe_interval_s"
        ),
        outage_probe_max_interval_s=_positive(
            outage.get("probe_max_interval_s"), 300.0, key="outage.probe_max_interval_s"
        ),
        outage_probe_urls=tuple(str(url).strip() for url in probe_urls if str(url).strip()),
        outage_probe_timeout_s=_positive(
            outage.get("probe_timeout_s"), 5.0, key="outage.probe_timeout_s"
        ),
        default_rps=_positive(raw.get("default_rps"), 1.0, key="default_rps"),
        max_page_bytes=_declared_int(
            raw.get("max_page_bytes"), 134_217_728, key="max_page_bytes", minimum=1
        ),
        frontier_lease_s=_positive(
            raw.get("frontier_lease_s"),
            transfer_max_s + FRONTIER_LEASE_MARGIN_S,
            key="frontier_lease_s",
        ),
        blocked_recheck_s=_positive(
            raw.get("blocked_recheck_s"), 21_600.0, key="blocked_recheck_s"
        ),
    )


@lru_cache(maxsize=1)
def get_fetch_policy() -> FetchPolicy:
    """Registry singleton for fetch timeouts/backoff; no code constants to edit.

    An absent ``web_politeness.fetch`` block means the documented defaults; an
    unreadable registry is an error and propagates (never silently bypassed).
    """
    from fmd.config import get_registry

    web = getattr(get_registry().acquire, "web_politeness", None)
    raw: dict[str, Any] = {}
    if isinstance(web, Mapping):
        raw.update(web.get("fetch") or {})
        # Crawl concurrency is a sibling block of `fetch` (same politeness
        # section); fold it in so one policy object carries every number.
        if isinstance(web.get("crawl"), Mapping):
            raw["crawl"] = web["crawl"]
        # default_rps is also a sibling of `fetch`; one policy reader for it.
        if web.get("default_rps") is not None:
            raw["default_rps"] = web["default_rps"]
    return fetch_policy_from_mapping(raw)


class NetworkUnavailable(RuntimeError):
    """The network is down; stop the stage instead of failing item by item."""

    reason = NETWORK_UNAVAILABLE

    def __init__(self, message: str) -> None:
        super().__init__(f"{NETWORK_UNAVAILABLE}: {message}")


@dataclass(frozen=True)
class NetworkFault:
    """A classified transport/HTTP failure and its handling policy."""

    kind: str
    reason: str
    retryable: bool
    message: str
    status: int | None = None


def _caused_by(exc: BaseException, wanted: tuple[type[BaseException], ...]) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, wanted):
            return True
        current = current.__cause__ or current.__context__
    return False


_DNS_MARKERS = (
    "name or service not known",
    "nodename nor servname",
    "temporary failure in name resolution",
    "getaddrinfo failed",
    "no address associated with hostname",
    "name resolution",
    "dns",
)


def _looks_like_dns(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _DNS_MARKERS)


def classify_exception(exc: BaseException) -> NetworkFault:
    """Map an ``httpx`` transport exception to a stable reason + retry policy.

    Every transport fault is retryable, DNS included: a link that vanishes
    and comes back is exactly the case the retry budget and the outage state
    machine exist for. The retries are bounded and spaced (see
    :class:`RetryPolicy` and :class:`NetworkGuard`), never a hammer. TLS and
    certificate errors are the exception: retrying does not fix a bad
    certificate, so they fail immediately.
    """
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, TransferDeadlineExceeded):
        return exc.fault
    if isinstance(exc, socket.gaierror):
        return NetworkFault("dns_failure", "dns_failure", True, text)
    if isinstance(exc, ConnectionError):
        return NetworkFault("connection_error", "connection_error", True, text)
    if isinstance(exc, OSError) and exc.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH):
        return NetworkFault("network_unreachable", NETWORK_UNAVAILABLE, True, text)
    if isinstance(exc, httpx.ConnectTimeout):
        return NetworkFault("connect_timeout", "connect_timeout", True, text)
    if isinstance(exc, httpx.ReadTimeout):
        return NetworkFault("read_timeout", "read_timeout", True, text)
    if isinstance(exc, httpx.WriteTimeout):
        return NetworkFault("write_timeout", "write_timeout", True, text)
    if isinstance(exc, httpx.PoolTimeout):
        return NetworkFault("pool_timeout", "pool_timeout", True, text)
    if isinstance(exc, httpx.ConnectError):
        if _caused_by(exc, (socket.gaierror,)) or _looks_like_dns(str(exc)):
            return NetworkFault("dns_failure", "dns_failure", True, text)
        lowered = str(exc).lower()
        if (
            _caused_by(exc, (ssl.SSLError,))
            or "ssl" in lowered
            or "certificate" in lowered
            or "tls" in lowered
        ):
            return NetworkFault("tls_error", "tls_error", False, text)
        if "network is unreachable" in lowered:
            return NetworkFault("network_unreachable", NETWORK_UNAVAILABLE, True, text)
        return NetworkFault("connection_error", "connection_error", True, text)
    if isinstance(exc, httpx.RemoteProtocolError):
        lowered = str(exc).lower()
        if "incomplete" in lowered or "peer closed" in lowered or "content-length" in lowered:
            return NetworkFault("truncated_body", "truncated_body", True, text)
        return NetworkFault("connection_reset", "connection_reset", True, text)
    if isinstance(exc, httpx.ReadError | httpx.WriteError):
        return NetworkFault("connection_reset", "connection_reset", True, text)
    if isinstance(exc, httpx.ProxyError):
        return NetworkFault("proxy_error", "proxy_error", False, text)
    if isinstance(exc, httpx.TransportError):
        return NetworkFault("connection_error", "connection_error", True, text)
    return NetworkFault("unexpected_error", "unexpected_error", False, text)


def error_fault_kind(error: str | None) -> str | None:
    """The ``<kind>:`` token a tier writes into ``FetchResult.error``."""
    return (error or "").split(":", 1)[0].strip() or None


def failure_is_retryable(*, status: int, error: str | None) -> bool:
    """Whether a fetch failure may succeed on a later attempt.

    An HTTP answer is judged by :func:`classify_status` (the one status
    table); a status-0 transport failure by the fault kind the tier wrote into
    ``error``. Anything unrecognised is NOT retryable: an unknown failure is
    never quietly downgraded to "try again" (invariant 11).
    """
    if status:
        return classify_status(status).retryable
    return error_fault_kind(error) in RETRYABLE_FAULT_KINDS


def classify_status(status: int, headers: dict[str, str] | None = None) -> NetworkFault:
    """Classify an HTTP answer. Only 429/408/425/5xx are retryable."""
    detail = f"HTTP {status}"
    if status == 429:
        return NetworkFault("rate_limited", "rate_limited", True, detail, status=status)
    if status in (408, 425):
        return NetworkFault("request_timeout", "request_timeout", True, detail, status=status)
    if 500 <= status < 600:
        return NetworkFault("server_error", "server_error", True, detail, status=status)
    if status in (401, 403):
        return NetworkFault("forbidden", "forbidden", False, detail, status=status)
    if status in (404, 410):
        return NetworkFault("not_found", "not_found", False, detail, status=status)
    return NetworkFault("http_error", "http_error", False, detail, status=status)


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Parse ``Retry-After`` as delta-seconds or an HTTP-date.

    Kept here (not in the crawl layer) so the LLM router, discovery clients and
    the fetch ladder all read the header the same way.
    """
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    now = now or datetime.now(UTC)
    return max(0.0, (when - now).total_seconds())


def backoff_delay(
    attempt: int,
    *,
    retry: RetryPolicy = DEFAULT_RETRY,
    retry_after: float | None = None,
    rng: Callable[[], float] = random.random,
) -> float:
    """Seconds to wait before ``attempt`` (1-based) is retried.

    Full jitter (``rng() * ceiling``) decorrelates parallel callers and avoids a
    thundering herd after an outage. A server ``Retry-After`` wins, capped.
    """
    if retry_after is not None and retry_after > 0:
        return min(retry_after, retry.max_retry_after)
    ceiling = min(retry.max_delay, retry.base_delay * (2 ** max(0, attempt - 1)))
    return max(0.0, rng() * ceiling)


class TransferDeadlineExceeded(httpx.ReadTimeout):
    """A streaming transfer outlived its total-transfer deadline.

    Subclasses :class:`httpx.ReadTimeout` so existing timeout handling sees a
    timeout, but carries the measurements the reason must record (bytes
    received, elapsed, rate, deadline, declared length). ``fault`` is the
    classified kind the fetch ladder writes as ``transfer_timeout``; it is
    deliberately not inline-retryable (the attempt already spent its whole
    budget) while remaining frontier-retryable through the timeout path.
    """

    def __init__(
        self,
        *,
        bytes_received: int,
        elapsed_s: float,
        deadline_s: float,
        content_length: int | None = None,
        projected_s: float | None = None,
        transfer_elapsed_s: float | None = None,
        request: httpx.Request | None = None,
    ) -> None:
        self.bytes_received = int(bytes_received)
        self.elapsed_s = float(elapsed_s)
        self.deadline_s = float(deadline_s)
        self.content_length = content_length
        #: Projected total transfer time at the observed rate when the abort
        #: was a projection (or a known-length hard expiry); ``None`` when no
        #: remaining-bytes estimate exists (unknown length).
        self.projected_s = float(projected_s) if projected_s is not None else None
        #: Transfer-phase elapsed (headers received -> abort) and the rate
        #: over that phase: the rate the projection was computed from, so
        #: ``projected_s`` recomputes exactly as
        #: ``elapsed_s + (content_length - bytes) / transfer_rate_bps``
        #: from the stored fields alone. ``None`` when the caller did not
        #: measure the transfer phase (hand-built raises in tests).
        self.transfer_elapsed_s = (
            float(transfer_elapsed_s) if transfer_elapsed_s is not None else None
        )
        self.transfer_rate_bps = (
            self.bytes_received / self.transfer_elapsed_s
            if self.transfer_elapsed_s is not None and self.transfer_elapsed_s > 0
            else None
        )
        self.rate_bytes_per_s = self.bytes_received / self.elapsed_s if self.elapsed_s > 0 else 0.0
        projected_text = f"{self.projected_s:.3f}" if self.projected_s is not None else "None"
        transfer_elapsed_text = (
            f"{self.transfer_elapsed_s:.3f}" if self.transfer_elapsed_s is not None else "None"
        )
        transfer_rate_text = (
            f"{self.transfer_rate_bps:.1f}" if self.transfer_rate_bps is not None else "None"
        )
        message = (
            f"transfer deadline exceeded: bytes={self.bytes_received} "
            f"elapsed_s={self.elapsed_s:.3f} deadline_s={self.deadline_s:.3f} "
            f"rate_bps={self.rate_bytes_per_s:.1f} projected_s={projected_text} "
            f"transfer_elapsed_s={transfer_elapsed_text} "
            f"transfer_rate_bps={transfer_rate_text} "
            f"content_length={content_length}"
        )
        super().__init__(message, request=request)
        self.fault = NetworkFault("transfer_timeout", "transfer_timeout", False, message)


@dataclass(frozen=True)
class ProbeAttempt:
    """One connectivity-probe request: what was asked and what came back."""

    url: str
    ok: bool
    latency_s: float
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "ok": self.ok,
            "latency_s": round(self.latency_s, 3),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ProbeReport:
    """Outcome of one connectivity probe: the attempts and the verdict.

    ``ok`` is true as soon as one configured URL produced an HTTP answer (any
    status: an answer proves the link is up; the probe host's own health is not
    what is being tested). Every attempt is kept so the crawl summary can show
    exactly which URL was asked, whether it answered, and how long it took.
    """

    ok: bool
    attempts: tuple[ProbeAttempt, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "attempts": [attempt.as_dict() for attempt in self.attempts]}


def probe_detail(report: ProbeReport) -> str:
    """One-line human description of a probe report (for logs and reasons)."""
    if not report.attempts:
        return "no probe URL attempted"
    attempt = next((item for item in report.attempts if item.ok), report.attempts[-1])
    verdict = "answered" if attempt.ok else "failed"
    detail = attempt.detail or "no detail"
    return f"{attempt.url} {verdict} in {attempt.latency_s * 1000:.0f}ms ({detail})"


def _probe_client(timeouts: Timeouts) -> httpx.Client:
    """Probe client: pooled-policy timeouts, system trust, no registry CA bundle.

    The registry CA bundle is for crawled hosts with incomplete chains; a
    known-good probe endpoint must verify against the system roots.
    """
    return make_client(timeouts=timeouts, http2=False)


def build_connectivity_probe(
    urls: Iterable[str],
    *,
    timeout_s: float = 5.0,
    client_factory: Callable[[Timeouts], httpx.Client] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[], ProbeReport] | None:
    """Build the outage-verification probe from registry probe URLs.

    The probe asks each configured URL in order and stops at the first HTTP
    answer. It exists because "several crawled hosts failed" is not evidence
    that the *network* is down: individual hosts are routinely dead or
    blocking while the link is fine, and aborting the crawl for them throws
    away all the work that could still succeed.

    The whole probe is bounded by ``timeout_s``: each attempt receives the
    remaining wall-clock budget as its httpx timeout, so a hanging probe can
    never stall the crawl longer than the configured ceiling. ``None`` when no
    URL is configured: callers keep the historical abort-on-trip behaviour.
    """
    targets = tuple(str(url).strip() for url in urls if str(url).strip())
    if not targets:
        return None
    factory = client_factory or _probe_client

    def probe() -> ProbeReport:
        attempts: list[ProbeAttempt] = []
        deadline = clock() + timeout_s
        for url in targets:
            remaining = deadline - clock()
            if remaining <= 0:
                attempts.append(ProbeAttempt(url, False, 0.0, "probe deadline exhausted"))
                continue
            started = clock()
            try:
                client = factory(
                    Timeouts(
                        connect=remaining,
                        read=remaining,
                        write=remaining,
                        pool=remaining,
                        total=remaining,
                    )
                )
                try:
                    response = client.get(url)
                finally:
                    client.close()
            except (httpx.HTTPError, OSError) as exc:
                attempts.append(
                    ProbeAttempt(url, False, clock() - started, f"{type(exc).__name__}: {exc}")
                )
                continue
            attempts.append(
                ProbeAttempt(url, True, clock() - started, f"http_{response.status_code}")
            )
            return ProbeReport(True, tuple(attempts))
        return ProbeReport(False, tuple(attempts))

    return probe


class NetworkGuard:
    """Run-level outage breaker with a bounded, recoverable outage budget.

    Counts consecutive *network* faults (DNS, connect timeout, unreachable).
    The breaker only enters the outage state when failures span at least
    ``min_hosts`` distinct targets (registrable domains, when the caller groups
    them that way) within the window: a single slow or unreachable host is a
    *host* problem, handled by per-host backoff/quarantine, not a global outage.
    Requiring several distinct hosts keeps a genuine link-down (which fails on
    every host) distinct from one dead host.

    When a connectivity ``probe`` is configured, the breaker verifies before it
    believes itself: at the moment it would trip, and again before it would
    abort, it asks known-good endpoints whether the link answers. A healthy
    probe means the failures are per-host (dead or blocking sites): the streak
    is dropped and the crawl continues with the frontier's normal retry. Only a
    probe that also fails leads to the outage state or to
    :class:`NetworkUnavailable`. Without a probe the historical behaviour is
    kept (documented in ``config/acquire.yaml``).

    Once in outage the guard is a state machine, not an immediate abort:

    * **outage** - :meth:`check` sleeps until the next probe (exponential
      backoff with jitter, capped at ``max_probe_interval_s``) and then lets one
      fetch through. A failed probe schedules the next one; a successful fetch
      (:meth:`record_success`, called on any HTTP answer) closes the outage and
      resets the streak, so a flapping link resumes work instead of aborting.
    * **aborted** - ``outage_budget_s`` elapsed with no success and the
      connectivity probe failed too. :meth:`check` raises
      :class:`NetworkUnavailable`: the stage stops honestly instead of failing
      every remaining item.

    ``outage_budget_s=0`` restores the historical abort-on-trip behaviour
    (used by the single-endpoint LLM router). The fetch ladder builds its
    guard from the registry (``config/acquire.yaml``), so the crawl's outage
    budget is configuration, not a code constant.
    """

    def __init__(
        self,
        *,
        threshold: int = 3,
        min_hosts: int = 1,
        window_s: float = 120.0,
        outage_budget_s: float = 0.0,
        probe_interval_s: float = 30.0,
        max_probe_interval_s: float = 300.0,
        probe: Callable[[], ProbeReport] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.threshold = max(1, threshold)
        self.min_hosts = max(1, min_hosts)
        self.window_s = window_s
        self.outage_budget_s = max(0.0, float(outage_budget_s))
        self.probe_interval_s = max(0.001, float(probe_interval_s))
        self.max_probe_interval_s = max(self.probe_interval_s, float(max_probe_interval_s))
        #: Connectivity verification (None = historical abort-on-trip).
        self.probe = probe
        self._probe_lock = threading.Lock()
        self._probe_at: float | None = None
        self._probe_report: ProbeReport | None = None
        self._probe_history: list[dict[str, Any]] = []
        self._clock = clock
        self._lock = threading.Lock()
        self._sleeper = sleeper
        self._rng = rng
        self._events: list[tuple[float, str, str]] = []
        #: The breaker has detected an outage (still true while probing).
        self.tripped = False
        self.reason: str | None = None
        self._outage = False
        self._aborted = False
        self._outage_started_at: float | None = None
        self._next_probe_at = 0.0
        self._probes = 0
        self._recoveries = 0

    # ------------------------------------------------------ connectivity probe
    def _verify_network(self, now: float) -> ProbeReport | None:
        """Run (or reuse) the connectivity probe; record every probe outcome.

        A probe younger than ``probe_interval_s`` is reused: a budget that
        expires right after a trip-time probe must not probe twice in a row.
        The probe is bounded by its own ``timeout_s`` (see
        :func:`build_connectivity_probe`), so holding the guard while it runs
        can never stall a crawl for longer than that ceiling.
        """
        if self.probe is None:
            return None
        with self._probe_lock:
            if (
                self._probe_report is not None
                and self._probe_at is not None
                and now - self._probe_at < self.probe_interval_s
            ):
                return self._probe_report
            report = self.probe()
            self._probe_at = now
            self._probe_report = report
            self._probe_history.append({"at_s": round(now, 3), **report.as_dict()})
            return report

    def probe_history(self) -> list[dict[str, Any]]:
        """Recorded probe outcomes: each attempt's url, ok and latency."""
        with self._probe_lock:
            return list(self._probe_history)

    def check(self) -> None:
        """Let one probe through, or raise once the outage budget is spent.

        In the outage state this call *is* the probe gate: it sleeps until the
        next scheduled probe (never past the remaining budget) and returns so
        the caller can attempt one fetch. Any success resets the guard.
        """
        if self._aborted:
            raise NetworkUnavailable(
                self.reason or "the network is unavailable; aborting instead of retrying every item"
            )
        if not self._outage:
            return
        started = self._outage_started_at if self._outage_started_at is not None else self._clock()
        now = self._clock()
        remaining = self.outage_budget_s - (now - started)
        if remaining <= 0:
            self._abort(now)
        wait = self._next_probe_at - now
        if wait > 0:
            self._sleeper(min(wait, remaining))
            now = self._clock()
            if self.outage_budget_s - (now - started) <= 0:
                self._abort(now)

    def raise_if_exhausted(self) -> None:
        """Abort only when the outage budget is spent; never sleeps.

        Used on the final attempt of a request: a failed item still reports its
        own transport error, while an already-spent budget stops the stage.
        """
        if self._aborted:
            raise NetworkUnavailable(
                self.reason or "the network is unavailable; aborting instead of retrying every item"
            )
        if self._outage and self._outage_started_at is not None:
            now = self._clock()
            if self.outage_budget_s - (now - self._outage_started_at) <= 0:
                self._abort(now)

    def record_success(self) -> None:
        """Any answered fetch proves the link is up: close the outage."""
        with self._lock:
            if self._aborted:
                return
            self._events.clear()
            # A real answer outranks a cached negative probe: a new suspicion
            # within the probe interval must probe again, not trust it.
            with self._probe_lock:
                if self._probe_report is not None and not self._probe_report.ok:
                    self._probe_at = None
                    self._probe_report = None
            if not self._outage:
                return
            self._recover(self._clock(), "a fetch succeeded")

    def _recover(self, now: float, detail: str) -> None:
        """Leave the outage state and reset the streak, logging why."""
        elapsed = now - (self._outage_started_at if self._outage_started_at is not None else now)
        self._recoveries += 1
        self._outage = False
        self._outage_started_at = None
        self._next_probe_at = 0.0
        self._probes = 0
        self.tripped = False
        self.reason = None
        self._events.clear()
        logger.warning("network outage cleared after %.1fs (%s); resuming", elapsed, detail)

    def record_failure(self, target: str, fault: NetworkFault) -> None:
        if self._aborted or fault.kind not in OUTAGE_KINDS:
            return
        with self._lock:
            now = self._clock()
            if self._outage:
                # A failed probe: keep backing off, the budget gates the abort.
                self._schedule_probe(now)
                return
            self._events = [event for event in self._events if now - event[0] <= self.window_s]
            self._events.append((now, target, fault.kind))
            if len(self._events) < self.threshold:
                return
            hosts = sorted({event_target for _, event_target, _ in self._events})
            # A single host (or fewer than ``min_hosts`` distinct hosts) is a host
            # problem, not a global outage: leave it to per-host backoff/quarantine.
            if len(hosts) < self.min_hosts:
                return
            kinds = sorted({kind for _, _, kind in self._events})
            failures = len(self._events)
            report = self._verify_network(now)
            if report is not None and report.ok:
                # The link answered a known-good endpoint: these failures are
                # per-host (dead or blocking sites), which the frontier retry
                # and per-host backoff already own. Never enter the outage state.
                self._events.clear()
                logger.warning(
                    "network outage suspected (%d failures across %d domains: %s) but "
                    "the connectivity probe succeeded (%s); treating them as per-host",
                    failures,
                    len(hosts),
                    ", ".join(kinds),
                    probe_detail(report),
                )
                return
            probe_note = (
                f" Connectivity probe failed too ({probe_detail(report)})."
                if report is not None
                else ""
            )
            self.reason = (
                f"{self.threshold} consecutive transport failures ({', '.join(kinds)}) "
                f"across {len(hosts)} distinct domains ({', '.join(hosts[:5])})."
                f"{probe_note} "
                "The network looks down; backing off and probing for up to "
                f"{self.outage_budget_s:g}s before aborting this stage."
            )
            self.tripped = True
            self._outage = True
            self._outage_started_at = now
            self._probes = 0
            logger.warning("network outage detected: %s", self.reason)
            self._schedule_probe(now)

    def _schedule_probe(self, now: float) -> None:
        """Exponential probe spacing with equal jitter (never a hammer)."""
        ceiling = min(self.max_probe_interval_s, self.probe_interval_s * (2**self._probes))
        self._probes += 1
        delay = ceiling * (0.5 + 0.5 * self._rng())
        self._next_probe_at = now + delay

    def _abort(self, now: float) -> None:
        """Abort the stage - unless the connectivity probe proves the link is up.

        A budget can expire while the network is perfectly fine (every failed
        host was simply dead). The probe is the last word: if it answers, the
        outage was per-host, so recover and let the crawl continue; only a
        failing probe (or no probe at all) raises :class:`NetworkUnavailable`.
        """
        report = self._verify_network(now)
        if report is not None and report.ok:
            self._recover(now, f"connectivity probe succeeded ({probe_detail(report)})")
            return
        elapsed = now - (self._outage_started_at if self._outage_started_at is not None else now)
        self._aborted = True
        self._outage = False
        self.tripped = True
        base = self.reason or "the network is unavailable"
        probe_note = (
            f" Connectivity probe failed too ({probe_detail(report)})."
            if report is not None
            else ""
        )
        self.reason = (
            f"{base}{probe_note} No successful fetch in {elapsed:.0f}s "
            f"(budget {self.outage_budget_s:g}s); aborting this stage."
        )
        raise NetworkUnavailable(self.reason)

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
            self.tripped = False
            self.reason = None
            self._outage = False
            self._aborted = False
            self._outage_started_at = None
            self._next_probe_at = 0.0
            self._probes = 0
            with self._probe_lock:
                # The recorded history is evidence and survives a reset; only
                # the reuse cache is invalidated so the next suspicion probes.
                self._probe_at = None
                self._probe_report = None

    def state(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            started = self._outage_started_at
            with self._probe_lock:
                probe_state = (
                    self._probe_report.as_dict() if self._probe_report is not None else None
                )
                probe_checks = len(self._probe_history)
            return {
                "tripped": self.tripped,
                "aborted": self._aborted,
                "outage": self._outage,
                "outage_elapsed_s": (
                    (now - started) if (self._outage and started is not None) else 0.0
                ),
                "outage_budget_s": self.outage_budget_s,
                "next_probe_in_s": max(0.0, self._next_probe_at - now) if self._outage else 0.0,
                "probes": self._probes,
                "recoveries": self._recoveries,
                "failures": len(self._events),
                "distinct_hosts": len({target for _, target, _ in self._events}),
                "connectivity_probe": probe_state,
                "connectivity_probes": probe_checks,
                "reason": self.reason,
            }


def build_guard(
    policy: FetchPolicy | None = None,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> NetworkGuard:
    """Build the run-level outage breaker from the registry fetch policy.

    The fetch ladder shares one guard across every tier; the LLM router keeps
    its own single-endpoint guard (``min_hosts=1``, no outage budget, no
    probe). All thresholds are registry data (``config/acquire.yaml``
    ``web_politeness.fetch.outage``), including the connectivity probe URLs
    that decide whether a suspected outage is real.
    """
    resolved = policy or get_fetch_policy()
    return NetworkGuard(
        threshold=resolved.outage_threshold,
        min_hosts=resolved.outage_min_hosts,
        window_s=resolved.outage_window_s,
        outage_budget_s=resolved.outage_budget_s,
        probe_interval_s=resolved.outage_probe_interval_s,
        max_probe_interval_s=resolved.outage_probe_max_interval_s,
        probe=build_connectivity_probe(
            resolved.outage_probe_urls, timeout_s=resolved.outage_probe_timeout_s
        ),
        clock=clock,
        sleeper=sleeper,
        rng=rng,
    )


def make_client(
    *,
    timeouts: Timeouts = DEFAULT_TIMEOUTS,
    transport: httpx.BaseTransport | None = None,
    headers: dict[str, str] | None = None,
    base_url: str = "",
    follow_redirects: bool = True,
    http2: bool = True,
    limits: httpx.Limits | None = None,
    verify: ssl.SSLContext | bool = True,
) -> httpx.Client:
    """Build a pooled, timeout-bound client.

    This is the *only* place a real ``httpx.Client`` is constructed. Call sites
    must not pass their own limits: a bare client defaults to five keep-alive
    connections per host, which on a choppy link turns into reconnect storms.
    ``verify`` may carry an extra-CA SSLContext (never ``False`` — TLS checks
    stay on, invariant 9).
    """
    if headers is None:
        from fmd.settings import get_settings

        headers = {"User-Agent": get_settings().user_agent}
    options: dict[str, Any] = {
        "timeout": timeouts.as_httpx(),
        "headers": headers,
        "follow_redirects": follow_redirects,
        "limits": limits
        or httpx.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=30.0),
        "transport": transport,
        "verify": verify,
    }
    if base_url:
        options["base_url"] = base_url
    if http2:
        try:
            return httpx.Client(http2=True, **options)
        except ImportError:  # h2 extra absent; HTTP/1.1 is fine
            pass
    return httpx.Client(http2=False, **options)


def request_with_retries(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    retry: RetryPolicy = DEFAULT_RETRY,
    retry_statuses: Iterable[int] = RETRYABLE_STATUSES,
    headers: dict[str, str] | None = None,
    content: bytes | None = None,
    json: Any | None = None,
    params: dict[str, Any] | None = None,
    guard: NetworkGuard | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
    clock: Callable[[], float] = time.monotonic,
    timeouts: Timeouts | None = None,
    target: str | None = None,
) -> httpx.Response:
    """Issue one request, retrying only transient faults.

    Raises the original ``httpx`` exception when retries are exhausted and
    :class:`NetworkUnavailable` when the outage breaker trips. ``MockTransport``
    tests inject ``sleep`` so elapsed time stays bounded. A per-request
    ``timeouts`` override is how robots.txt and per-host tiers bound the wait
    without rebuilding the pooled client. ``target`` is the host identity the
    breaker groups failures by (the registrable domain, when known); it defaults
    to the URL hostname.
    """
    if guard is not None:
        guard.check()
    per_request = timeouts.as_httpx() if timeouts is not None else None
    statuses = frozenset(retry_statuses)
    target = target or urlsplit(url).hostname or url
    attempts = max(1, retry.max_attempts)
    last_exc: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = client.request(
                method,
                url,
                headers=headers,
                content=content,
                json=json,
                params=params,
                **({"timeout": per_request} if per_request is not None else {}),
            )
        except httpx.HTTPError as exc:
            last_exc = exc
            fault = classify_exception(exc)
            if guard is not None:
                guard.record_failure(target, fault)
            if not fault.retryable or attempt >= attempts:
                if guard is not None:
                    guard.raise_if_exhausted()
                raise
            if guard is not None:
                guard.check()
            sleep(backoff_delay(attempt, retry=retry, rng=rng))
            continue
        except OSError as exc:  # a socket error that escaped httpx
            fault = classify_exception(exc)
            if guard is not None:
                guard.record_failure(target, fault)
            if not fault.retryable or attempt >= attempts:
                if guard is not None:
                    guard.raise_if_exhausted()
                raise
            if guard is not None:
                guard.check()
            sleep(backoff_delay(attempt, retry=retry, rng=rng))
            continue

        if response.status_code in statuses and attempt < attempts:
            retry_after = parse_retry_after(response.headers.get("retry-after"))
            delay = backoff_delay(attempt, retry=retry, retry_after=retry_after, rng=rng)
            # Drain the body without buffering it; the retry supersedes it.
            response.close()
            sleep(delay)
            continue
        if guard is not None:
            guard.record_success()
        return response

    assert last_exc is not None  # pragma: no cover - loop always returns or raises
    raise last_exc


#: --- LLM-specific timeout scaling -------------------------------------------

#: Worst-case decoding speed assumed when sizing a read timeout. A 26B MoE on
#: this host decodes ~100 tok/s; 16 tok/s leaves a 6x margin for a busy server
#: without turning a dead endpoint into a five-minute wait.
LLM_TOKENS_PER_SECOND = 16.0
LLM_MIN_READ_S = 30.0
LLM_MAX_READ_S = 600.0


def llm_timeouts(
    max_tokens: int | None,
    *,
    connect: float = 4.0,
    pool: float = 4.0,
    minimum_read: float = LLM_MIN_READ_S,
    maximum_read: float = LLM_MAX_READ_S,
) -> Timeouts:
    """Read timeout that scales with the completion budget.

    A fixed 120 s is wrong in both directions: too short for a 4k-token local
    completion on CPU, needlessly long for a 200-token classification. The
    estimate is ``30 s + max_tokens / 16``, capped at 600 s.
    """
    budget = max(0, int(max_tokens or 0))
    read = min(maximum_read, max(minimum_read, minimum_read + budget / LLM_TOKENS_PER_SECOND))
    return Timeouts(
        connect=connect,
        read=read,
        write=min(read, 60.0),
        pool=pool,
        total=None,
    )


_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"})


def is_local_endpoint(url: str) -> bool:
    """True for a loopback/host-alias endpoint (the single-GPU llama.cpp server)."""
    host = (urlsplit(url).hostname or "").lower()
    return host in _LOCAL_HOSTS or host.startswith("127.")


def hf_download_env() -> dict[str, str]:
    """Env defaults for Hugging Face artifact fetches (Docling, prefetch).

    ``huggingface_hub`` uses these for its own metadata/download calls. They are
    intentionally conservative for a slow link: a dead endpoint surfaces in
    10 s instead of the 10-minute default, and a stalled transfer is retried
    rather than slept on. Export these before a prefetch in a network-poor
    environment; the pipeline only *reads* artifacts from cache.
    """
    return {
        "HF_HUB_ETAG_TIMEOUT": "10",
        "HF_HUB_DOWNLOAD_TIMEOUT": "30",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }


# ---------------------------------------------------------------------------
# Browser tier (patchright / Playwright) policy
# ---------------------------------------------------------------------------

#: Browser navigations are the slowest, most failure-prone outbound path on a
#: bad link: DNS, TLS, JS challenge, then dozens of subresources. Every value is
#: environment-switchable so a host can tune without a code change; defaults
#: assume <1 MiB/s and frequent drops.
BROWSER_ENV_DEFAULTS: dict[str, str] = {
    "FMD_BROWSER_NAV_TIMEOUT_MS": "20000",
    "FMD_BROWSER_ACTION_TIMEOUT_MS": "5000",
    "FMD_BROWSER_SELECTOR_TIMEOUT_MS": "5000",
    "FMD_BROWSER_NETWORK_IDLE_TIMEOUT_MS": "8000",
    "FMD_BROWSER_WAIT_NETWORK_IDLE": "0",
    "FMD_BROWSER_MAX_PAGE_BYTES": str(8 * 1024 * 1024),
    "FMD_BROWSER_BLOCK_ASSETS": "1",
    "FMD_BROWSER_MAX_CONCURRENCY_PER_DOMAIN": "1",
    "FMD_BROWSER_HARD_KILL_GRACE_MS": "3000",
    "FMD_BROWSER_LAUNCH_TIMEOUT_MS": "15000",
    "FMD_BROWSER_PROFILE_DIR": "",
}


def _env_int(env: dict[str, str], key: str, default: int) -> int:
    try:
        return max(0, int(env.get(key, str(default))))
    except (TypeError, ValueError):
        return default


def _env_bool(env: dict[str, str], key: str, default: bool) -> bool:
    raw = env.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class BrowserPolicy:
    """Explicit timeouts and load caps for the patchright tier.

    ``navigation_timeout`` bounds ``page.goto``; ``network_idle_timeout`` is a
    *best-effort* extra wait and is off by default because a page with a dead
    analytics beacon would otherwise never be idle. ``selector_timeout`` is for
    callers that need a specific element. ``max_page_bytes`` refuses a runaway
    page instead of buffering it.
    """

    navigation_timeout_ms: int = 20_000
    action_timeout_ms: int = 5_000
    selector_timeout_ms: int = 5_000
    network_idle_timeout_ms: int = 8_000
    wait_network_idle: bool = False
    max_page_bytes: int = 8 * 1024 * 1024
    block_assets: bool = True
    max_concurrency_per_domain: int = 1
    hard_kill_grace_ms: int = 3_000
    launch_timeout_ms: int = 15_000
    profile_dir: str = ""

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> BrowserPolicy:
        values = {**BROWSER_ENV_DEFAULTS, **(env if env is not None else {})}
        return cls(
            navigation_timeout_ms=_env_int(values, "FMD_BROWSER_NAV_TIMEOUT_MS", 20_000),
            action_timeout_ms=_env_int(values, "FMD_BROWSER_ACTION_TIMEOUT_MS", 5_000),
            selector_timeout_ms=_env_int(values, "FMD_BROWSER_SELECTOR_TIMEOUT_MS", 5_000),
            network_idle_timeout_ms=_env_int(values, "FMD_BROWSER_NETWORK_IDLE_TIMEOUT_MS", 8_000),
            wait_network_idle=_env_bool(values, "FMD_BROWSER_WAIT_NETWORK_IDLE", False),
            max_page_bytes=_env_int(values, "FMD_BROWSER_MAX_PAGE_BYTES", 8 * 1024 * 1024),
            block_assets=_env_bool(values, "FMD_BROWSER_BLOCK_ASSETS", True),
            max_concurrency_per_domain=_env_int(
                values, "FMD_BROWSER_MAX_CONCURRENCY_PER_DOMAIN", 1
            ),
            hard_kill_grace_ms=_env_int(values, "FMD_BROWSER_HARD_KILL_GRACE_MS", 3_000),
            launch_timeout_ms=_env_int(values, "FMD_BROWSER_LAUNCH_TIMEOUT_MS", 15_000),
            profile_dir=values.get("FMD_BROWSER_PROFILE_DIR", ""),
        )


_BROWSER_ERROR_MAP: tuple[tuple[tuple[str, ...], NetworkFault], ...] = (
    (
        ("err_name_not_resolved", "name not resolved", "getaddrinfo"),
        NetworkFault("dns_failure", "dns_failure", False, "browser: DNS resolution failed"),
    ),
    (
        ("err_internet_disconnected", "internet_disconnected", "network is unreachable"),
        NetworkFault(
            "network_unreachable", NETWORK_UNAVAILABLE, True, "browser: network disconnected"
        ),
    ),
    (
        ("err_connection_timed_out", "err_timed_out", "timeout", "timed out"),
        NetworkFault("connect_timeout", "connect_timeout", True, "browser: navigation timed out"),
    ),
    (
        ("err_connection_reset", "err_connection_closed", "connection reset"),
        NetworkFault("connection_reset", "connection_reset", True, "browser: connection reset"),
    ),
    (
        ("err_connection_refused", "err_connection_failed"),
        NetworkFault("connection_error", "connection_error", True, "browser: connection failed"),
    ),
    (
        ("err_cert", "ssl", "certificate"),
        NetworkFault("tls_error", "tls_error", False, "browser: TLS/certificate error"),
    ),
    (
        ("target crashed", "page crashed", "crashed"),
        NetworkFault("browser_crash", "browser_crash", False, "browser: renderer crashed"),
    ),
    (
        ("frame was detached", "frame detached", "detached"),
        NetworkFault("detached_frame", "detached_frame", True, "browser: frame detached"),
    ),
    (
        ("target closed", "browser has been closed"),
        NetworkFault("browser_closed", "browser_closed", True, "browser: closed mid-navigation"),
    ),
)


def classify_browser_error(message: str) -> NetworkFault:
    """Map a Playwright/patchright error string onto the HTTP taxonomy.

    Playwright surfaces network failures as error *strings*, not typed
    exceptions, so this is the browser equivalent of
    :func:`classify_exception`. Unknown failures are non-retryable: a browser
    tier is the last escalation, and guessing "retry" risks a zombie Chromium.
    """
    lowered = (message or "").lower()
    for markers, fault in _BROWSER_ERROR_MAP:
        if any(marker in lowered for marker in markers):
            return fault
    return NetworkFault(
        "browser_error", "browser_error", False, f"browser: {message or 'unknown failure'}"
    )
