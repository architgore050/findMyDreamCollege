"""The fetch ladder: httpx -> curl_cffi -> MCP browser -> Firecrawl Local -> quarantine.

Escalation happens **only** on a block signal (403/503 or a
``cf-mitigated`` response header). A 429 is a rate limit, answered with
politeness backoff / ``Retry-After`` at the tier that received it, never with
stealth escalation (CR-55). A 404/410 is terminal and is returned from
the first tier. Every result carries the tier, elapsed time, final URL and the
robots decision so the snapshot layer can record how a page was obtained.

The external tiers are not in-process engines: the MCP browser tier
(:mod:`fmd.fetch.mcp_browser`) drives vanilla ``@playwright/mcp`` over stdio,
and the Firecrawl Local tier (:mod:`fmd.fetch.firecrawl_local`)
talks to a locally served ``firecrawl-local`` with ``FIRECRAWL_CLOUD=off``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode

import httpx

from fmd.fetch.failure_log import (
    FetchCompletion,
    FetchFailure,
    failure_kind_for,
    institution_hint,
    is_failure,
    record_completion,
    record_failure,
)
from fmd.fetch.politeness import (
    PolitenessManager,
    SystemClock,
    parse_retry_after,
    registrable_domain,
)
from fmd.fetch.robots import RobotsCache
from fmd.fetch.types import (
    BLOCK_STATUSES,
    FetchRequest,
    FetchResult,
    ResponseTooLarge,
    TierFetcher,
    TierUnavailable,
    UnsupportedReplay,
)
from fmd.frontier.state import DomainStateStore
from fmd.net.policy import (
    TIMEOUT_FAULT_KINDS,
    NetworkFault,
    NetworkGuard,
    NetworkUnavailable,
    RetryPolicy,
    Timeouts,
    TransferDeadlineExceeded,
    backoff_delay,
    build_guard,
    classify_exception,
    get_fetch_policy,
    make_client,
)

logger = logging.getLogger(__name__)

TIER_HTTPX = "httpx"
TIER_CURL_CFFI = "curl_cffi"
TIER_MCP_BROWSER = "playwright_mcp"
TIER_FIRECRAWL_LOCAL = "firecrawl_local"
TIER_QUARANTINE = "quarantine"
TIER_ROBOTS = "robots"


def _guard_target(url: str) -> str:
    """The host identity the outage breaker groups failures by.

    The registrable domain (eTLD+1) so two subdomains of one institution count
    as a single host. A malformed URL is data and degrades to the raw string;
    a missing crawl extra (tldextract) is a deployment failure and propagates.
    """
    from urllib.parse import urlsplit

    try:
        domain = registrable_domain(url)
    except ValueError:  # urlsplit rejects the URL: group by the raw string
        return url.lower()
    if domain:
        return domain
    return (urlsplit(url).hostname or url).lower()


def _lower_headers(headers) -> dict[str, str]:
    return {str(key).lower(): str(value) for key, value in dict(headers).items()}


def _content_length(value: str | None) -> int | None:
    """Declared body size, or ``None`` when absent/unparsable (never guessed)."""
    if value is None:
        return None
    try:
        parsed = int(str(value).strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _set_header(headers: dict[str, str], name: str, value: str) -> None:
    """Case-insensitive overwrite; caller casing is otherwise preserved."""
    lowered = name.lower()
    for key in [key for key in headers if key.lower() == lowered]:
        del headers[key]
    headers[name] = value


def _merged_headers(request: FetchRequest) -> dict[str, str]:
    """Caller headers plus conditional validators.

    Conditional headers are *merged into* the replay shape: a POST's
    ``Content-Type``/``Referer``/custom headers survive revalidation, and an
    explicit validator already on the caller's headers is replaced by the
    stored (newer) one only when the request carries one.
    """
    headers = {str(key): str(value) for key, value in dict(request.headers or {}).items()}
    if request.etag:
        _set_header(headers, "If-None-Match", request.etag)
    if request.last_modified:
        _set_header(headers, "If-Modified-Since", request.last_modified)
    if request.referer:
        _set_header(headers, "Referer", request.referer)
    return headers


def _method(request: FetchRequest) -> str:
    return str(request.method or "GET").upper()


def _payload(request: FetchRequest) -> tuple[bytes | None, str | None]:
    """Encode a request body and its implied content type, if any.

    ``json_body`` wins over ``body``. A mapping body is form-urlencoded (the
    persisted NABH shape); bytes/str pass through untouched so a caller that
    already encoded a payload is not re-encoded.
    """
    if request.json_body is not None:
        return (
            json.dumps(request.json_body, separators=(",", ":")).encode("utf-8"),
            "application/json",
        )
    body = request.body
    if body is None:
        return None, None
    if isinstance(body, (bytes, bytearray, memoryview)):
        return bytes(body), None
    if isinstance(body, str):
        return body.encode("utf-8"), None
    if isinstance(body, Mapping):
        return urlencode(dict(body), doseq=True).encode("utf-8"), (
            "application/x-www-form-urlencoded"
        )
    raise TypeError(f"unsupported request body type {type(body).__name__}")


def _prepared(request: FetchRequest) -> tuple[str, dict[str, str], bytes | None]:
    """Method, merged headers and encoded payload for a replaying tier."""
    method = _method(request)
    headers = _merged_headers(request)
    payload, content_type = _payload(request)
    if content_type is not None and not any(key.lower() == "content-type" for key in headers):
        headers["Content-Type"] = content_type
    return method, headers, payload


class HttpxFetcher:
    """Primary tier. Pooled, HTTP/2 when the server offers it.

    Timeouts and retries come from :mod:`fmd.net.policy`; this tier never
    constructs a bare client. Status retries are disabled here on purpose: a
    403/503 is a *block signal* the ladder escalates on, not something to
    hammer with the same fingerprint; a 429 is left to politeness backoff.
    """

    name = TIER_HTTPX

    def __init__(
        self,
        client=None,
        *,
        timeout: float | Timeouts | None = None,
        transport=None,
        retry: RetryPolicy | None = None,
        guard: NetworkGuard | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self._client = client
        self._owns_client = client is None
        #: One pooled client per TLS trust setting (migration 0016 CA bundles):
        #: an incomplete-chain host gets its own verify context, every other
        #: host keeps the default. The key is the resolved bundle path ("" = none).
        self._clients: dict[str, Any] = {}
        #: The crawl drain fetches distinct domains in parallel, so the
        #: get-or-create above must not race into two pools for one bundle.
        self._clients_lock = threading.Lock()
        policy = get_fetch_policy()
        if timeout is None:
            self.timeouts = policy.timeouts
        elif isinstance(timeout, Timeouts):
            self.timeouts = timeout
        else:
            # Backwards-compatible scalar: it is the read timeout.
            self.timeouts = replace(policy.timeouts, read=float(timeout))
        self.timeout = self.timeouts.read
        self.transport = transport
        # Two attempts total: the ladder already has three tiers, so a long
        # internal retry budget would multiply into a hammer. The budget itself
        # is registry data (config/acquire.yaml web_politeness.fetch.retry).
        self.retry = retry or policy.retry
        self.guard = guard
        self._sleeper = sleeper or time.sleep

    def _get_client(self, url: str = ""):
        if self._client is not None:
            return self._client
        policy = get_fetch_policy()
        bundle = policy.bundle_for(url) or policy.ca_bundle or ""
        with self._clients_lock:
            client = self._clients.get(bundle)
            if client is None:
                from fmd.settings import get_settings

                client = make_client(
                    timeouts=self.timeouts,
                    transport=self.transport,
                    headers={"User-Agent": get_settings().user_agent},
                    verify=policy.verify_for(url),
                )
                self._clients[bundle] = client
        return client

    def fetch(self, request: FetchRequest) -> FetchResult:
        """Stream the body under the registry total-transfer deadline.

        The per-phase timeouts bound idle gaps only; a drip-feeding host
        otherwise holds this worker indefinitely. The deadline scales with
        the declared content-length (``FetchPolicy.transfer_deadline_s``)
        and expiry raises :class:`TransferDeadlineExceeded` without an
        inline retry (the attempt already spent its budget). Other
        transport faults keep the bounded retry/guard behaviour of
        ``request_with_retries`` (status retries stay off: a block signal
        belongs to the ladder, not to this tier).
        """
        method, headers, payload = _prepared(request)
        policy = get_fetch_policy()
        timeouts = request.timeouts or policy.for_host(request.url)
        client = self._get_client(request.url)
        guard = self.guard
        if guard is not None:
            guard.check()
        attempts = max(1, self.retry.max_attempts)
        target = _guard_target(request.url)
        for attempt in range(1, attempts + 1):
            started = time.monotonic()
            try:
                body = bytearray()
                with client.stream(
                    method,
                    request.url,
                    headers=headers,
                    content=payload,
                    timeout=timeouts.as_httpx(),
                ) as response:
                    content_length = _content_length(response.headers.get("content-length"))
                    deadline_s = policy.transfer_deadline_s(content_length)
                    # The rate projection measures the transfer phase only
                    # (headers received -> now): including connect/TLS would
                    # poison the rate for a transfer that then drips at a
                    # legitimate rate. The hard deadline still runs from the
                    # attempt start above.
                    transfer_started = time.monotonic()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > policy.max_page_bytes:
                            # Physical bound enforced mid-stream (CR-54): the
                            # partial body is discarded and the coded failure
                            # carries both numbers — never a silent truncation.
                            raise ResponseTooLarge(len(body), policy.max_page_bytes)
                        now = time.monotonic()
                        elapsed_s = now - started
                        transfer_elapsed_s = now - transfer_started
                        projected_s = policy.transfer_projection_exceeded_s(
                            bytes_received=len(body),
                            transfer_elapsed_s=transfer_elapsed_s,
                            total_elapsed_s=elapsed_s,
                            content_length=content_length,
                        )
                        if elapsed_s > deadline_s or projected_s is not None:
                            # Hard expiry below the projection sample: still
                            # record the raw projection for the park reason
                            # (the abort decision above stays sample-gated).
                            if (
                                projected_s is None
                                and content_length
                                and len(body) < content_length
                                and transfer_elapsed_s > 0
                                and body
                            ):
                                projected_s = elapsed_s + (content_length - len(body)) / (
                                    len(body) / transfer_elapsed_s
                                )
                            raise TransferDeadlineExceeded(
                                bytes_received=len(body),
                                elapsed_s=elapsed_s,
                                deadline_s=deadline_s,
                                content_length=content_length,
                                projected_s=projected_s,
                                transfer_elapsed_s=transfer_elapsed_s,
                            )
                    status = response.status_code
                    final_url = str(response.url)
                    response_headers = _lower_headers(response.headers)
            except TransferDeadlineExceeded:
                raise
            except (httpx.HTTPError, OSError) as exc:
                fault = classify_exception(exc)
                if guard is not None:
                    guard.record_failure(target, fault)
                if not fault.retryable or attempt >= attempts:
                    if guard is not None:
                        guard.raise_if_exhausted()
                    raise
                if guard is not None:
                    guard.check()
                self._sleeper(backoff_delay(attempt, retry=self.retry))
                continue
            if guard is not None:
                guard.record_success()
            return FetchResult(
                url=request.url,
                final_url=final_url,
                status=status,
                headers=response_headers,
                body=bytes(body),
                fetcher_tier=self.name,
                method=method,
            )
        raise AssertionError(
            "unreachable: streaming loop always returns or raises"
        )  # pragma: no cover

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None
        for client in self._clients.values():
            with contextlib.suppress(Exception):
                client.close()
        self._clients.clear()


class CurlCffiFetcher:
    """Second tier: browser TLS fingerprint impersonation."""

    name = TIER_CURL_CFFI

    def __init__(
        self,
        *,
        impersonate: str = "chrome",
        timeout: float | None = None,
        guard: NetworkGuard | None = None,
    ) -> None:
        self.impersonate = impersonate
        self.timeout = get_fetch_policy().curl_timeout if timeout is None else timeout
        self.guard = guard

    def _guard_failure(self, url: str, exc: BaseException) -> None:
        """Map a curl_cffi transport error onto the shared outage taxonomy.

        Failures are attributed to the request's registrable domain (not the
        tier name), so the breaker's distinct-host rule counts real hosts.
        """
        if self.guard is None:
            return
        target = _guard_target(url)
        text = str(exc).lower()
        if "name or service not known" in text or "could not resolve" in text:
            self.guard.record_failure(
                target, NetworkFault("dns_failure", "dns_failure", False, str(exc))
            )
        elif "timed out" in text or "timeout" in text:
            self.guard.record_failure(
                target, NetworkFault("connect_timeout", "connect_timeout", True, str(exc))
            )
        elif "network is unreachable" in text:
            self.guard.record_failure(
                target,
                NetworkFault("network_unreachable", "network_unavailable", True, str(exc)),
            )

    def fetch(self, request: FetchRequest) -> FetchResult:
        try:
            from curl_cffi import requests as curl_requests
        except ModuleNotFoundError as exc:  # pragma: no cover - depends on install
            raise TierUnavailable(
                "curl_cffi tier is unavailable. Install the crawl extra: `uv sync --extra crawl`."
            ) from exc

        from fmd.settings import get_settings

        if self.guard is not None:
            self.guard.check()
        method, headers, payload = _prepared(request)
        if not any(key.lower() == "user-agent" for key in headers):
            headers["User-Agent"] = get_settings().user_agent
        timeout = request.timeouts.read if request.timeouts is not None else self.timeout
        try:
            response = curl_requests.request(
                method,
                request.url,
                data=payload,
                headers=headers,
                impersonate=self.impersonate,
                timeout=timeout,
                allow_redirects=True,
            )
        except Exception as exc:
            self._guard_failure(request.url, exc)
            raise
        if self.guard is not None:
            self.guard.record_success()
        # The curl tier buffers via its sync API; the registry physical bound
        # is still enforced on the received bytes with the same coded
        # failure (CR-54) instead of an unbounded body flowing downstream.
        cap = get_fetch_policy().max_page_bytes
        content = response.content or b""
        if len(content) > cap:
            raise ResponseTooLarge(len(content), cap)
        return FetchResult(
            url=request.url,
            final_url=str(response.url),
            status=response.status_code,
            headers=_lower_headers(response.headers),
            body=content,
            fetcher_tier=self.name,
            method=method,
        )


class BrowserNavigationError(RuntimeError):
    """A browser-tier failure with an already-classified fault."""

    def __init__(self, fault: NetworkFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.kind}: {detail}")


def _attach_guard(fetchers: Iterable[TierFetcher], guard: NetworkGuard) -> None:
    """Share one outage breaker across every tier (and the robots cache)."""
    for fetcher in fetchers:
        if getattr(fetcher, "guard", None) is None and hasattr(fetcher, "guard"):
            fetcher.guard = guard  # type: ignore[attr-defined]


def default_fetchers() -> list[TierFetcher]:
    """The tier order. The stealth tiers are lazy: importing and spawning both
    happen on first use, so the base install still works without them."""
    from fmd.fetch.firecrawl_local import FirecrawlLocalFetcher
    from fmd.fetch.mcp_browser import PlaywrightMCPFetcher

    return [
        HttpxFetcher(),
        CurlCffiFetcher(),
        PlaywrightMCPFetcher(),
        FirecrawlLocalFetcher(),
    ]


class FetchLadder:
    """Runs one URL through the tier ladder with robots + politeness applied."""

    def __init__(
        self,
        *,
        fetchers: Iterable[TierFetcher] | None = None,
        robots: RobotsCache | None = None,
        politeness: PolitenessManager | None = None,
        clock: SystemClock | None = None,
        sleeper: Callable[[float], None] | None = None,
        guard: NetworkGuard | None = None,
        stage: str | None = None,
        domain_state: DomainStateStore | None = None,
    ) -> None:
        self.fetchers = list(fetchers) if fetchers is not None else default_fetchers()
        self.clock = clock or SystemClock()
        # One politeness truth (CR-49): the manager, the robots cache and any
        # frontier quarantine all read/write the SAME domain-state store, and
        # the manager's default rate is the registry's default_rps (single
        # reader: fmd.net.policy.FetchPolicy), never a hardcoded copy here.
        # An injected manager keeps its own store (and rate); robots then
        # shares that store unless a domain_state was passed explicitly.
        resolved_store = domain_state
        if politeness is not None:
            self.politeness = politeness
            if resolved_store is None:
                resolved_store = politeness.store
        else:
            from fmd.frontier.state import InMemoryDomainStateStore

            if resolved_store is None:
                resolved_store = InMemoryDomainStateStore()
            self.politeness = PolitenessManager(
                resolved_store,
                clock=self.clock,
                default_rps=get_fetch_policy().default_rps,
            )
        domain_state = resolved_store
        self.sleeper = sleeper or time.sleep
        # One breaker for the whole ladder. A *global* outage requires failures
        # across several distinct registrable domains (registry:
        # web_politeness.fetch.outage); one slow host is left to per-host
        # backoff/quarantine instead of aborting the stage. The guard's probe
        # backoff uses the ladder's clock/sleeper so tests stay instant and a
        # real run waits for real.
        self.guard = guard or build_guard(clock=self.clock.monotonic, sleeper=self.sleeper)
        _attach_guard(self.fetchers, self.guard)
        # robots.txt uses the same truthful UA and the same tier ladder, so a
        # 403 (UA/appearance block) escalates instead of being read as a
        # `Disallow: /` policy. Sharing the instances keeps one client pool.
        # The persisted domain store (Postgres in a real crawl) backs the
        # robots cache, so a restart does not re-fetch every robots.txt and
        # robots decisions are auditable in ``domain_politeness``. Without one
        # (tests, standalone fetches) it keeps an in-process store.
        self.robots = robots or RobotsCache(
            clock=self.clock,
            fetchers=self.fetchers,
            store=domain_state,
            politeness=self.politeness,
            sleeper=self.sleeper,
        )
        # Recorded on every scrape-failure log entry so `fmd failures` can
        # attribute losses to the pipeline stage that asked for the URL.
        self.stage = stage

    # ------------------------------------------------------------------- helpers
    def _elapsed_ms(self, start: float) -> float:
        return round((self.clock.monotonic() - start) * 1000.0, 3)

    def _refused(
        self,
        url: str,
        *,
        tier: str,
        error: str,
        robots=None,
        status: int = 0,
        quarantined: bool = False,
        start: float | None = None,
        method: str = "GET",
    ) -> FetchResult:
        return FetchResult(
            url=url,
            final_url=url,
            status=status,
            fetcher_tier=tier,
            elapsed_ms=0.0 if start is None else self._elapsed_ms(start),
            robots=robots,
            error=error,
            quarantined=quarantined,
            method=method,
        )

    # -------------------------------------------------------------------- public
    def close(self) -> None:
        """Release every tier's pooled resources (clients, spawned servers).

        Best-effort and idempotent: injected test fetchers without ``close``
        are skipped; a failing close is logged and never raised. Long-running
        callers (the orchestrator worker, the CLI verdict-live stream) call
        this on shutdown so the MCP browser server does not outlive the run.
        """
        for fetcher in self.fetchers:
            closer = getattr(fetcher, "close", None)
            if not callable(closer):
                continue
            try:
                closer()
            except Exception as exc:  # noqa: BLE001 - shutdown must never raise
                logger.info("tier %s close failed: %s", getattr(fetcher, "name", "?"), exc)

    def fetch(
        self,
        url: str | FetchRequest,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
        referer: str | None = None,
    ) -> FetchResult:
        """One URL through the ladder, with any failure appended to the log.

        This wrapper is the *single* logging exit (:mod:`fmd.fetch.failure_log`):
        every failure outcome of :meth:`_fetch_impl` — transport exceptions,
        ``robots_disallowed``, ``domain_quarantined``, ``unsupported_replay``,
        404/410/4xx/5xx, ``all_tiers_blocked`` — is recorded best-effort, and a
        stage-level exception (no result to inspect) is recorded too, then
        re-raised unchanged. Logging never breaks the fetch path.
        """
        request = (
            url
            if isinstance(url, FetchRequest)
            else FetchRequest(url=url, etag=etag, last_modified=last_modified, referer=referer)
        )
        start = self.clock.monotonic()
        try:
            result = self._fetch_impl(request)
        except Exception as exc:  # stage-level exit: no result to inspect
            self._record_completion_if_any(None, request.url, start, exception=exc)
            self._record_failure_if_any(None, request.url, start, exception=exc)
            raise
        self._record_completion_if_any(result, request.url, start)
        self._record_failure_if_any(result, request.url, start)
        return result

    def _record_completion_if_any(
        self,
        result: FetchResult | None,
        url: str,
        start: float,
        *,
        exception: Exception | None = None,
    ) -> None:
        """Append one completion record for *every* fetch (success too).

        Best-effort like the failure log: telemetry never breaks the fetch
        path. ``kind`` is ``ok`` for a usable answer, else the failure
        taxonomy's kind (or the classified fault / exception type).
        """
        try:
            try:
                domain = registrable_domain(url)
            except Exception:  # attribution degrades to the hostname, never fails
                from urllib.parse import urlsplit

                domain = (urlsplit(url).hostname or "").lower() or None
            if result is None:
                if exception is None:
                    return
                fault = getattr(exception, "fault", None)
                kind = fault.kind if fault is not None else type(exception).__name__
                record_completion(
                    FetchCompletion(
                        ts=utcnow(),
                        url=url,
                        domain=domain,
                        tier="none",
                        elapsed_ms=self._elapsed_ms(start),
                        bytes=0,
                        status=0,
                        kind=kind,
                        method="GET",
                        final_url=url,
                        stage=self.stage,
                        error=str(exception),
                    )
                )
                return
            kind = "ok" if not is_failure(result) else failure_kind_for(result)
            record_completion(
                FetchCompletion(
                    ts=utcnow(),
                    url=url,
                    domain=domain,
                    tier=result.fetcher_tier,
                    elapsed_ms=result.elapsed_ms or self._elapsed_ms(start),
                    bytes=len(result.body or b""),
                    status=result.status,
                    kind=kind,
                    method=result.method or "GET",
                    final_url=result.final_url,
                    stage=self.stage,
                    error=result.error,
                )
            )
        except Exception as exc:  # logging must never break the fetch path
            logger.warning("could not record fetch completion for %s: %s", url, exc)
            return

    def _record_failure_if_any(
        self,
        result: FetchResult | None,
        url: str,
        start: float,
        *,
        exception: Exception | None = None,
    ) -> None:
        """Append one scrape-failure record if this fetch was a failure.

        Best-effort by contract: any error here is swallowed so the fetch path
        can never break on logging.
        """
        try:
            if result is None:
                if exception is None:
                    return
                record_failure(
                    FetchFailure(
                        ts=utcnow(),
                        url=url,
                        status=0,
                        error=str(exception),
                        kind=type(exception).__name__,
                        tier="none",
                        method="GET",
                        elapsed_ms=self._elapsed_ms(start),
                        institution=institution_hint(url),
                        stage=self.stage,
                    )
                )
                return
            if not is_failure(result):
                return
            record_failure(
                FetchFailure(
                    ts=utcnow(),
                    url=url,
                    final_url=result.final_url,
                    status=result.status,
                    error=result.error,
                    kind=failure_kind_for(result),
                    tier=result.fetcher_tier,
                    robots_reason=(result.robots.reason if result.robots else None),
                    method=result.method or "GET",
                    elapsed_ms=result.elapsed_ms or self._elapsed_ms(start),
                    institution=institution_hint(url),
                    stage=self.stage,
                )
            )
        except Exception as exc:  # logging must never break the fetch path
            logger.warning("could not record fetch failure for %s: %s", url, exc)
            return

    def _fetch_impl(self, request: FetchRequest) -> FetchResult:
        url = request.url
        method = _method(request)
        self.guard.check()

        decision = self.robots.decision(url)
        if not decision.allowed:
            logger.info("fetch refused by robots: %s (%s)", url, decision.reason)
            return self._refused(
                url,
                tier=TIER_ROBOTS,
                error="robots_disallowed",
                robots=decision,
                method=method,
            )
        if decision.crawl_delay is not None:
            self.politeness.set_crawl_delay(url, decision.crawl_delay)
        if self.politeness.is_quarantined(url):
            return self._refused(
                url,
                tier=TIER_QUARANTINE,
                error="domain_quarantined",
                robots=decision,
                quarantined=True,
                method=method,
            )

        delay = self.politeness.note_request(url)
        if delay > 0:
            self.sleeper(delay)

        start = self.clock.monotonic()
        last_result: FetchResult | None = None
        unavailable: list[str] = []
        unsupported: list[tuple[str, str]] = []
        for index, fetcher in enumerate(self.fetchers):
            try:
                result = fetcher.fetch(request)
            except TierUnavailable as exc:
                logger.info("tier %s unavailable for %s: %s", fetcher.name, url, exc)
                unavailable.append(f"{fetcher.name}: {exc}")
                continue
            except UnsupportedReplay as exc:
                # Never downgrade a POST to GET. Record the honest refusal and
                # keep the ladder moving (a later tier may be able to replay).
                logger.info("tier %s cannot replay %s for %s: %s", fetcher.name, method, url, exc)
                unsupported.append((fetcher.name, str(exc)))
                continue
            except NetworkUnavailable:
                # The link is gone. Do not turn it into one status-0 result per
                # URL: abort the stage so the caller can stop with a reason.
                raise
            except ResponseTooLarge as exc:
                # Physical size bound crossed mid-stream (CR-54): an honest,
                # coded failure — the partial body is never stored. Not a
                # block signal (no escalation) and not a host fault (no
                # timeout backoff): the next tier would face the same body.
                logger.warning("tier %s oversize for %s: %s", fetcher.name, url, exc)
                result = FetchResult(
                    url=url,
                    final_url=url,
                    status=0,
                    fetcher_tier=fetcher.name,
                    error=str(exc),
                    method=method,
                )
                self.politeness.record_response(url, 0)
                result.elapsed_ms = self._elapsed_ms(start)
                result.robots = decision
                return result
            except Exception as exc:  # transport failure: do not escalate
                fault = getattr(exc, "fault", None) or classify_exception(exc)
                logger.warning("tier %s failed for %s (%s): %s", fetcher.name, url, fault.kind, exc)
                # Back off *this host* instead of raising global concurrency.
                # A transfer deadline is not inline-retryable but is a timeout
                # for host-backoff purposes all the same.
                if fault.retryable or fault.kind in TIMEOUT_FAULT_KINDS:
                    self.politeness.note_timeout(url)
                result = FetchResult(
                    url=url,
                    final_url=url,
                    status=0,
                    fetcher_tier=fetcher.name,
                    error=f"{fault.kind}: {exc}",
                    method=method,
                )
                self.politeness.record_response(url, 0)
                result.elapsed_ms = self._elapsed_ms(start)
                result.robots = decision
                return result

            result.fetcher_tier = fetcher.name
            result.robots = decision
            result.method = method
            retry_after = parse_retry_after(result.headers.get("retry-after"), now=self.clock.now())
            self.politeness.record_response(url, result.status, retry_after=retry_after)

            if result.blocked and index < len(self.fetchers) - 1:
                logger.info(
                    "block signal %s from tier %s for %s; escalating",
                    result.status,
                    fetcher.name,
                    url,
                )
                last_result = result
                continue
            if result.blocked:
                last_result = result
                break

            # 304, 404/410, 4xx and success all stop here.
            result.elapsed_ms = self._elapsed_ms(start)
            return result

        # Every tier was blocked (or no tier could answer).
        if last_result is None:
            if unsupported and not unavailable:
                tier, detail = unsupported[-1]
                return self._refused(
                    url,
                    tier=tier,
                    error=f"unsupported_replay: {detail}",
                    robots=decision,
                    start=start,
                    method=method,
                )
            if unavailable:
                raise TierUnavailable(
                    f"no fetch tier could run for {url}. Missing tiers: " + "; ".join(unavailable)
                )
            return self._refused(
                url,
                tier=TIER_QUARANTINE,
                error="no_fetch_tiers",
                robots=decision,
                start=start,
                method=method,
            )
        self.politeness.record_response(url, 0)
        if not self.politeness.is_quarantined(url):
            # A Retry-After already set a shorter/longer quarantine; keep it.
            self.politeness.quarantine(url)
        base = last_result or result_from_unavailable(url, TIER_QUARANTINE, "no tier available")
        return FetchResult(
            url=url,
            final_url=base.final_url,
            status=base.status if base.status in BLOCK_STATUSES else 0,
            headers=base.headers,
            body=b"",
            fetcher_tier=TIER_QUARANTINE,
            elapsed_ms=self._elapsed_ms(start),
            robots=decision,
            error="all_tiers_blocked",
            quarantined=True,
            method=method,
        )


def result_from_unavailable(url: str, tier: str, message: str) -> FetchResult:
    return FetchResult(
        url=url,
        final_url=url,
        status=0,
        fetcher_tier=tier,
        error=f"tier_unavailable: {message}",
    )


def fetch(url: str, *, ladder: FetchLadder | None = None) -> FetchResult:
    """Convenience wrapper; the ladder instance is reusable/pooled."""
    return (ladder or FetchLadder()).fetch(url)


def utcnow() -> datetime:
    return datetime.now(UTC)
